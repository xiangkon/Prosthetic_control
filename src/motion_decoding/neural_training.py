"""Deterministic indexed-window fitting with trial-balanced loss and validation early stop."""
import math
import random
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .models.cnn_lstm import CNNLSTMAngle
from .waveform import WaveformWindows,fit_scalers


def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)


class EarlyStopping:
    def __init__(self,patience,min_delta):
        self.patience=patience;self.min_delta=min_delta
        self.best=float('inf');self.significant_best=float('inf');self.best_epoch=0;self.wait=0

    def update(self,score,epoch):
        if not math.isfinite(score):raise ValueError('Nonfinite validation score')
        improved=score<self.best
        if improved:self.best=score;self.best_epoch=epoch
        if score<self.significant_best-self.min_delta:
            self.significant_best=score;self.wait=0
        else:self.wait+=1
        return improved,self.wait>=self.patience


def cpu_state(model):
    return {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}


def new_model(scalers,device,dropout=.2,masked_indices=None,input_representation='waveform',sequence_length=20,window_samples=400):
    xs,ys,_,_=scalers
    if input_representation=='feature_sequence':
        from .models.feature_cnn_lstm import FeatureCNNLSTMAngle
        return FeatureCNNLSTMAngle(xs.mean,xs.scale,ys.mean,ys.scale,dropout,sequence_length,masked_indices=masked_indices).to(device)
    return CNNLSTMAngle(xs.mean,xs.scale,ys.mean,ys.scale,dropout=dropout,masked_indices=masked_indices,window_samples=window_samples).to(device)


def neural_dataset(trials,input_representation='waveform',window_samples=400):
    if input_representation=='feature_sequence':
        from .feature_sequence import FeatureSequenceWindows
        return FeatureSequenceWindows(trials)
    return WaveformWindows(trials,window_samples)


@torch.inference_mode()
def predict_trials(model,trials,batch_size,device):
    model.eval()
    dataset=neural_dataset(trials,getattr(model,'input_representation','waveform'),getattr(model,'window_samples',400))
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0,pin_memory=device.type=='cuda')
    parts=[]
    for x,_,_ in loader:
        parts.append(model(x.to(device,non_blocking=True)).cpu().numpy())
    values=np.concatenate(parts)
    if not np.isfinite(values).all():raise ValueError('Nonfinite model prediction')
    return {trial.key:values[dataset.offsets[j]:dataset.offsets[j+1]] for j,trial in enumerate(trials)}


def validation_score(model,trials,batch_size,device):
    predictions=predict_trials(model,trials,batch_size,device)
    scale=model.y_scale.detach().cpu().numpy()
    scores=[np.sqrt(np.mean(((predictions[t.key]-t.y)/scale)**2,axis=0)) for t in trials]
    return float(np.mean(scores))


def fit_network(trials,validation,settings,seed,device,fold,fixed_epochs=None,target='angle',dropout=.2,masked_indices=None,input_representation='waveform',sequence_length=20,window_samples=400,waveform_input_standardization='training_zscore'):
    if target not in ('angle','velocity'):raise ValueError('Unknown neural target')
    if validation and {t.key for t in trials}&{t.key for t in validation}:
        raise ValueError('Training/validation trial leakage')
    seed_everything(seed)
    if input_representation=='feature_sequence':
        from .feature_sequence import fit_scalers as feature_scalers
        scalers=feature_scalers(trials)
    else:scalers=fit_scalers(trials,window_samples)
    if waveform_input_standardization=='identity':
        if input_representation!='waveform':raise ValueError('Identity scaling requires waveform input')
        from .models.ridge import Standardizer
        xs,ys,baseline,covered=scalers
        scalers=(Standardizer(np.zeros_like(xs.mean),np.ones_like(xs.scale),xs.constant.copy()),ys,baseline,covered)
    elif waveform_input_standardization!='training_zscore':raise ValueError('Unsupported input standardization')
    if target=='velocity':
        scalers=(scalers[0],scalers[1],np.zeros_like(scalers[2]),scalers[3])
    model=new_model(scalers,device,dropout,masked_indices,input_representation,sequence_length,window_samples)
    dataset=neural_dataset(trials,input_representation,window_samples)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(dataset,batch_size=settings['batch_size'],shuffle=True,generator=generator,
                      num_workers=0,pin_memory=device.type=='cuda',drop_last=False)
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'],betas=(.9,.999),
                               eps=1e-8,weight_decay=settings['weight_decay'])
    stopping=EarlyStopping(settings['patience'],settings['min_delta'])
    best_state=None;history=[];started=perf_counter()
    maximum=settings['max_epochs'] if fixed_epochs is None else fixed_epochs
    for epoch in range(1,maximum+1):
        tick=perf_counter();model.train();loss_sum=0.
        for x,y,weights in loader:
            x,y,weights=(v.to(device,non_blocking=True) for v in (x,y,weights))
            optimizer.zero_grad(set_to_none=True)
            prediction=model(x)
            loss=((((prediction-y)/model.y_scale)**2).mean(1)*weights).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),settings['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
            loss_sum+=loss.item()*len(x)
        score=None;stop=False
        if validation:
            score=validation_score(model,validation,settings['batch_size'],device)
            improved,stop=stopping.update(score,epoch)
            if improved:best_state=cpu_state(model)
        row=dict(phase='cross_validation' if validation else 'final',fold=fold,seed=seed,epoch=epoch,
                 train_standardized_mse=loss_sum/len(dataset),validation_standardized_rmse=score,
                 is_best_epoch=False,seconds=perf_counter()-tick)
        history.append(row)
        if epoch==1 or epoch%5==0 or stop or epoch==maximum:
            print(f'{fold} seed={seed} epoch={epoch}/{maximum} train_MSE={row["train_standardized_mse"]:.5f}'
                  +(f' val_sRMSE={score:.5f} best_epoch={stopping.best_epoch}' if score is not None else '')
                  +f' epoch_s={row["seconds"]:.2f}',flush=True)
        if stop:break
    if validation:
        model.load_state_dict(best_state)
        for row in history:row['is_best_epoch']=row['epoch']==stopping.best_epoch
    info=dict(seed=seed,fold=fold,fit_trials=[t.key for t in trials],validation_trials=[t.key for t in validation],
              best_epoch=stopping.best_epoch if validation else maximum,
              best_validation_standardized_rmse=stopping.best if validation else None,
              stop_epoch=epoch,early_stopped=bool(validation and epoch<maximum),seconds=perf_counter()-started,
              x_mean=scalers[0].mean.tolist(),x_scale=scalers[0].scale.tolist(),
              x_constant=scalers[0].constant.tolist(),covered_unique_input_samples=scalers[3],
              target=target,target_unit='rad/s' if target=='velocity' else 'rad',dropout=model.dropout.p,
              y_constant=scalers[1].constant.tolist(),masked_channel_indices=list(model.masked_indices))
    suffix='rad_s' if target=='velocity' else 'rad'
    info.update({f'y_mean_{suffix}':scalers[1].mean.tolist(),f'y_scale_{suffix}':scalers[1].scale.tolist()})
    if input_representation=='feature_sequence':
        info['covered_unique_feature_frames']=info.pop('covered_unique_input_samples')
        info['input_representation']=input_representation
    elif window_samples!=400:info['window_samples']=window_samples
    if waveform_input_standardization!='training_zscore':info['waveform_input_standardization']=waveform_input_standardization
    model.eval()
    return model,history,info,scalers[2]
