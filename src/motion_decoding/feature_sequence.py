"""Trailing RMS/MAV/WL sequences, with input-only history validity."""
import numpy as np
import torch
from torch.utils.data import Dataset

from .features import extract_features, window_plan
from .models.ridge import Standardizer, trial_weights


def build_sequences(signal, edge_valid, targets, time, window, step, length, features=None, feature_parameters=None):
    if type(length) is not int or length < 4:
        raise ValueError('Feature sequence length must be an integer >=4')
    plan=window_plan(signal,edge_valid,targets,window,step)
    input_plan=window_plan(signal,edge_valid,np.zeros((len(signal),1)),window,step)
    valid=input_plan['keep'].copy()
    # A frame and its history must not bridge an acquisition clock gap.
    differences=np.diff(time)
    clock_bad=~np.isclose(differences,1/2000.,atol=1e-7,rtol=1e-5)
    prefix=np.r_[0,np.cumsum(clock_bad,dtype=np.int64)]
    starts=plan['starts'];stops=plan['stops']
    valid &= (prefix[stops-1]-prefix[starts])==0
    prefix=np.r_[0,np.cumsum(~valid,dtype=np.int64)]
    ends=np.arange(length-1,len(starts))
    supported=np.zeros(len(starts),bool)
    supported[ends]=(prefix[ends+1]-prefix[ends-length+1])==0
    plan['reasons'][~supported] |= 8
    plan['keep']=plan['reasons']==0
    frames=extract_features(signal,starts[valid],window,features or ['RMS','MAV','WL'],feature_parameters)
    lookup=np.full(len(starts),-1,dtype=np.int64)
    lookup[valid]=np.arange(valid.sum())
    chosen=np.flatnonzero(plan['keep'])
    indices=lookup[chosen[:,None]-np.arange(length-1,-1,-1)]
    return plan,frames,indices


def fit_scalers(trials):
    frames=[t.feature_frames[np.unique(t.sequence_indices)] for t in trials]
    values=np.concatenate(frames)
    xs=Standardizer.fit(values)
    y=np.concatenate([t.y for t in trials])
    ys=Standardizer.fit(y)
    baseline=trial_weights(np.concatenate([t.groups for t in trials]))@y
    return xs,ys,baseline,len(values)


class FeatureSequenceWindows(Dataset):
    def __init__(self,trials):
        if not trials or len({t.key for t in trials})!=len(trials):
            raise ValueError('Expected distinct nonempty feature-sequence trials')
        self.trials=trials
        self.frames=[torch.as_tensor(t.feature_frames,dtype=torch.float32) for t in trials]
        self.targets=[torch.as_tensor(t.y,dtype=torch.float32) for t in trials]
        self.offsets=np.r_[0,np.cumsum([len(t.y) for t in trials])]
        self.factors=[float(self.offsets[-1])/(len(trials)*len(t.y)) for t in trials]

    def __len__(self):return int(self.offsets[-1])

    def __getitem__(self,index):
        group=int(np.searchsorted(self.offsets,index,side='right')-1)
        local=int(index-self.offsets[group]);trial=self.trials[group]
        feature_count=self.frames[group].shape[1]//10
        x=self.frames[group][trial.sequence_indices[local]].reshape(-1,feature_count,10).permute(1,2,0).contiguous()
        return x,self.targets[group][local],np.float32(self.factors[group])
