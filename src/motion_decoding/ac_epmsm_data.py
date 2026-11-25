"""EMG-driven sequences retain missing labels; scoring keeps the legacy grid."""
from dataclasses import dataclass
import numpy as np

from .data import load_trials
from .features import window_plan,extract_features
from src.visualization.emg.data import EmgData


@dataclass
class Sequence:
    trial: object
    rms: np.ndarray
    q: np.ndarray
    starts: np.ndarray
    segments: list
    evaluation_positions: np.ndarray


def load_sequences(config,splits,tracker):
    reader=dict(config,model='cnn_lstm',selection_strategy='bidirectional_repeat_cv')
    trials=load_trials(reader,splits,tracker,representation='waveform')
    result=[]
    for trial in trials:
        emg=EmgData(trial.metadata['input'])
        plan=window_plan(trial.signal,emg.edge_valid,np.zeros((len(trial.signal),4)),400,20)
        starts=plan['starts'][plan['keep']];indices=starts+399
        with np.load(trial.metadata['labels'],allow_pickle=False) as z:
            columns=[z['q_names'].tolist().index(n) for n in config['targets']]
            q=z['q'][indices][:,columns].copy()
        breaks=(np.diff(starts)!=20)|(~np.isclose(np.diff(emg.time[indices]),.01,rtol=1e-5,atol=1e-7))
        segments=np.split(np.arange(len(starts)),np.flatnonzero(breaks)+1)
        positions=np.searchsorted(starts,trial.start_indices)
        if not np.array_equal(starts[positions],trial.start_indices):raise ValueError('Legacy evaluation windows lost')
        np.testing.assert_array_equal(q[positions],trial.y)
        rms=extract_features(trial.signal,starts,400,['RMS'])
        result.append(Sequence(trial,rms,q,starts,segments,positions))
    return result


def weighted_quantile(values,weights,probability):
    order=np.argsort(values,kind='stable');x=values[order];w=weights[order]
    if not len(x) or not np.isfinite(x).all() or np.any(w<=0):raise ValueError('Invalid weighted quantile')
    c=np.cumsum(w);index=np.searchsorted(c,probability*c[-1],side='left')
    return float(x[min(index,len(x)-1)])


def fit_statistics(sequences):
    rms=np.concatenate([s.rms for s in sequences]);rw=np.concatenate([np.full(len(s.rms),1/len(s.rms)) for s in sequences])
    low=np.array([weighted_quantile(rms[:,i],rw,.05) for i in range(10)])
    high=np.array([weighted_quantile(rms[:,i],rw,.99) for i in range(10)])
    if np.any(high-low<=np.maximum(1e-6,1e-6*np.maximum(high,1.))):raise ValueError('Unresponsive RMS channel')
    means=[];second=[];lower=[];upper=[]
    for k in range(4):
        values=[s.q[np.isfinite(s.q[:,k]),k] for s in sequences]
        if any(not len(v) for v in values):raise ValueError('Trial has no angle supervision for an output')
        means.append(np.mean([v.mean() for v in values]));second.append(np.mean([np.mean(v*v) for v in values]))
        vals=np.concatenate(values);weights=np.concatenate([np.full(len(v),1/len(v)) for v in values])
        lower.append(weighted_quantile(vals,weights,.01)-.35);upper.append(weighted_quantile(vals,weights,.99)+.35)
    scale=np.sqrt(np.maximum(0,np.array(second)-np.array(means)**2))
    return dict(b=low,s=high,mean=np.array(means),scale=np.maximum(scale,1e-3),raw_scale=scale,
                lower=np.array(lower),upper=np.array(upper),quantile_method='inverse weighted empirical CDF, equal total trial weight',baseline_policy='training_P5_no_verified_independent_rest')


def pack(sequences,stats):
    segments=[];groups=[];counts=[np.isfinite(s.q).sum(0) for s in sequences]
    for group,s in enumerate(sequences):
        u=np.maximum(0,(s.rms-stats['b'])/(stats['s']-stats['b']))
        a=np.column_stack([(u[:,0]+u[:,1])/2,(u[:,2]+u[:,3])/2,u[:,4:]])
        for ix in s.segments:segments.append((a[ix],s.q[ix],group));groups.append(group)
    length=max(len(a) for a,_,_ in segments);shape=(length,len(segments))
    A=np.zeros((*shape,8));Y=np.full((*shape,4),np.nan);W=np.zeros((*shape,4))
    for b,(a,q,g) in enumerate(segments):
        A[:len(a),b]=a;Y[:len(a),b]=q
        W[:len(a),b]=np.isfinite(q)/(len(sequences)*4*counts[g])
    return A,Y,W,np.array(groups)


def predictions(sequences,packed_q):
    result={};column=0
    for s in sequences:
        full=np.full((len(s.starts),4),np.nan)
        for ix in s.segments:
            full[ix]=packed_q[:len(ix),column];column+=1
        if not np.isfinite(full).all():raise ValueError('Nonfinite state prediction')
        result[s.trial.key]=full[s.evaluation_positions]
    return result
