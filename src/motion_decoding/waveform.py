"""In-memory continuous records and indexed windows, without feature extraction."""
import numpy as np
import torch
from torch.utils.data import Dataset

from .models.ridge import Standardizer,trial_weights


def fit_scalers(trials,window=400):
    total=0; summed=np.zeros(10); squared=np.zeros(10)
    for trial in trials:
        coverage=np.zeros(len(trial.signal)+1,dtype=np.int64)
        np.add.at(coverage,trial.start_indices,1)
        np.add.at(coverage,trial.start_indices+window,-1)
        values=np.asarray(trial.signal[np.cumsum(coverage[:-1])>0],dtype=np.float64)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError('Invalid covered training waveform samples')
        total+=len(values);summed+=values.sum(0);squared+=(values*values).sum(0)
    mean=summed/total
    scale=np.sqrt(np.maximum(0,squared/total-mean**2))
    constant=scale<=np.finfo(float).eps*np.maximum(1.,abs(mean))
    x_scaler=Standardizer(mean,np.where(constant,1.,scale),constant)
    y=np.concatenate([t.y for t in trials])
    y_scaler=Standardizer.fit(y)
    baseline=trial_weights(np.concatenate([t.groups for t in trials]))@y
    return x_scaler,y_scaler,baseline,total


class WaveformWindows(Dataset):
    def __init__(self,trials,window=400):
        if not trials or len({t.key for t in trials})!=len(trials):
            raise ValueError('Expected distinct nonempty trial records')
        self.trials=trials;self.window=window
        self.signals=[torch.from_numpy(t.signal) for t in trials]
        self.targets=[torch.as_tensor(t.y,dtype=torch.float32) for t in trials]
        self.offsets=np.r_[0,np.cumsum([len(t.y) for t in trials])]
        self.factors=[float(self.offsets[-1])/(len(trials)*len(t.y)) for t in trials]

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self,index):
        group=int(np.searchsorted(self.offsets,index,side='right')-1)
        local=int(index-self.offsets[group]);trial=self.trials[group]
        start=int(trial.start_indices[local])
        x=self.signals[group][start:start+self.window].T.unsqueeze(0)
        return x,self.targets[group][local],np.float32(self.factors[group])
