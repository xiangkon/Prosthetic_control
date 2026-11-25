"""Single-window CNN/LSTM four-coordinate regression; output units follow label scaling.

The historical CNNLSTMAngle class name is retained for existing angle models.
Velocity models use the same architecture with independent rad/s label scalers.
"""
import torch
import math
from numbers import Real
from torch import nn
from torch.nn import functional as F


def validate_dropout(value):
    if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or not 0<=value<1:
        raise ValueError('network.dropout must be a finite number in [0, 1)')
    return float(value)


def masked_channel_indices(config):
    """Resolve an optional named-channel ablation in the configured input order."""
    masking=config.get('channel_masking')
    if masking is None:return []
    if (not isinstance(masking,dict) or set(masking)!={'mode','channels'}
            or masking['mode']!='standardized_zero'):
        raise ValueError('channel_masking requires mode=standardized_zero and channels')
    names=[c['name'] for c in config['channels']]
    removed=masking['channels']
    if (not isinstance(removed,list) or any(not isinstance(v,str) for v in removed)
            or len(set(removed))!=len(removed) or any(v not in names for v in removed)
            or len(removed)>=len(names)):
        raise ValueError('Masked channels must be distinct input names and leave at least one channel')
    return [names.index(v) for v in removed]


class CNNLSTMAngle(nn.Module):
    def __init__(self,x_mean,x_scale,y_mean,y_scale,dropout=.2,masked_indices=None,window_samples=400):
        super().__init__()
        if type(window_samples) is not int or window_samples<4:
            raise ValueError('Expected an integer waveform window >=4 samples')
        self.window_samples=window_samples
        outputs=len(y_mean)
        if not 1<=outputs<=4:raise ValueError('Expected one to four decoder outputs')
        for name,value in [('x_mean',x_mean),('x_scale',x_scale),('y_mean',y_mean),('y_scale',y_scale)]:
            tensor=torch.as_tensor(value,dtype=torch.float32).clone()
            expected=10 if name.startswith('x_') else outputs
            if tensor.shape!=(expected,) or not torch.isfinite(tensor).all():
                raise ValueError('Invalid model standardization')
            if name.endswith('scale') and not (tensor>0).all():
                raise ValueError('Model scales must be positive')
            self.register_buffer(name,tensor)
        self.conv1=nn.Conv2d(1,32,(1,12))
        self.conv2=nn.Conv2d(32,32,(1,12))
        self.pool=nn.MaxPool2d((1,2),stride=(1,2))
        self.lstm=nn.LSTM(320,64,num_layers=3,batch_first=True,dropout=0.,bidirectional=False)
        self.dropout=nn.Dropout(validate_dropout(dropout))
        self.hidden=nn.Linear(64,32)
        self.output=nn.Linear(32,outputs)
        indices=[] if masked_indices is None else list(masked_indices)
        if (any(type(v) is not int or not 0<=v<10 for v in indices)
                or len(set(indices))!=len(indices) or len(indices)>=10):
            raise ValueError('Invalid masked channel indices')
        self.masked_indices=tuple(indices)
        keep=torch.ones((1,1,10,1),dtype=torch.bool) if indices else None
        if keep is not None:keep[:,:,indices,:]=False
        # The bundle config restores this deterministic mask. Keeping it outside
        # state_dict preserves strict loading of existing unmasked checkpoints.
        self.register_buffer('channel_keep',keep,persistent=False)

    def temporal_features(self,x):
        if x.ndim!=4 or tuple(x.shape[1:])!=(1,10,self.window_samples):
            raise ValueError(f'Expected [batch,1,10,{self.window_samples}] EMG waveforms')
        x=(x-self.x_mean.view(1,1,10,1))/self.x_scale.view(1,1,10,1)
        if self.channel_keep is not None:x=torch.where(self.channel_keep,x,0.)
        x=self.pool(F.relu(self.conv1(F.pad(x,(5,6,0,0)))))
        x=self.pool(F.relu(self.conv2(F.pad(x,(5,6,0,0)))))
        return x.permute(0,3,1,2).contiguous().flatten(2)

    def forward(self,x):
        # Each call starts with zero recurrent states; windows are independent.
        sequence,_=self.lstm(self.temporal_features(x))
        z=self.output(F.relu(self.hidden(self.dropout(sequence[:,-1]))))
        return z*self.y_scale+self.y_mean


class IndependentCNNLSTM(nn.Module):
    """Complete single-target networks; no shared CNN, LSTM or head parameters."""
    def __init__(self,models):
        super().__init__()
        if not models or any(len(m.y_scale)!=1 for m in models):
            raise ValueError('Independent models must each have one output')
        self.models=nn.ModuleList(models)

    @property
    def y_scale(self):return torch.cat([m.y_scale for m in self.models])

    @property
    def y_mean(self):return torch.cat([m.y_mean for m in self.models])

    @property
    def window_samples(self):return self.models[0].window_samples

    def forward(self,x):return torch.cat([m(x) for m in self.models],dim=1)

    def for_target(self,index):
        if not 0<=index<len(self.models):raise IndexError('Decoder target index out of range')
        return self.models[index]
