"""Temporal CNN-LSTM over three or six feature maps and ten muscle channels."""
import torch
from torch import nn
from torch.nn import functional as F

from .cnn_lstm import CNNLSTMAngle


class FeatureCNNLSTMAngle(CNNLSTMAngle):
    def __init__(self,x_mean,x_scale,y_mean,y_scale,dropout=.2,sequence_length=20,masked_indices=None):
        super().__init__(torch.zeros(10),torch.ones(10),y_mean,y_scale,dropout=dropout,masked_indices=masked_indices)
        if type(sequence_length) is not int or sequence_length<4:
            raise ValueError('Expected at least four feature frames')
        if len(x_mean) not in (30,60):raise ValueError('Expected 30 or 60 feature scales')
        self.feature_count=len(x_mean)//10
        for name,values in [('x_mean',x_mean),('x_scale',x_scale)]:
            tensor=torch.as_tensor(values,dtype=torch.float32).clone()
            if tensor.shape!=(10*self.feature_count,) or not torch.isfinite(tensor).all():raise ValueError('Feature scale dimensions differ')
            if name=='x_scale' and not (tensor>0).all():raise ValueError('Feature scales must be positive')
            setattr(self,name,tensor)
        self.conv1=nn.Conv2d(self.feature_count,32,(1,12))
        self.input_representation='feature_sequence'
        self.sequence_length=sequence_length

    def temporal_features(self,x):
        if x.ndim!=4 or tuple(x.shape[1:])!=(self.feature_count,10,self.sequence_length):
            raise ValueError(f'Expected [batch,{self.feature_count},10,sequence_length] feature maps')
        x=(x-self.x_mean.view(1,self.feature_count,10,1))/self.x_scale.view(1,self.feature_count,10,1)
        if self.channel_keep is not None:x=torch.where(self.channel_keep,x,0.)
        x=self.pool(F.relu(self.conv1(F.pad(x,(5,6,0,0)))))
        x=self.pool(F.relu(self.conv2(F.pad(x,(5,6,0,0)))))
        return x.permute(0,3,1,2).contiguous().flatten(2)
