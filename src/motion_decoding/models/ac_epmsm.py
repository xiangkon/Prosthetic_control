"""Angle-only 24-parameter equilibrium-point decoder; exact discrete adjoint."""
import numpy as np
from scipy.optimize import minimize
import json


def coefficients(a,parameters,r):
    g,h,k=parameters[:8],parameters[8:16],parameters[16:20]
    b=np.einsum('...i,ji->...j',a*g,r)
    K=np.einsum('...i,ji,ki->...jk',a*h,r,r)+np.diag(k)
    return b,K


def rollout(a,parameters,r,dt=.01):
    """a[T,segments,8]; independent segments start at their own equilibrium."""
    b,K=coefficients(a,parameters,r)
    # Solve against I once per input; reuse the transition operator for the adjoint.
    C=np.linalg.solve(np.eye(4)+dt*K,np.broadcast_to(np.eye(4),K.shape))
    z=np.empty_like(b);z[0]=np.linalg.solve(K[0],b[0,...,None])[...,0]
    for t in range(len(a)-1):z[t+1]=np.einsum('bij,bj->bi',C[t],z[t]+dt*b[t])
    return z+parameters[20:24],z,b,K,C


def objective(parameters,a,y,weights,r,mean,scale,penalty=1e-3,static=False):
    """Masked targets are never multiplied by NaN; trial-balanced angle loss."""
    if static:
        b,K=coefficients(a,parameters,r)
        z=np.linalg.solve(K,b[...,None])[...,0];q=z+parameters[20:24];C=None
    else:q,z,b,K,C=rollout(a,parameters,r)
    error=np.where(weights>0,q-y,0.)
    loss=float(np.sum(weights*(error/scale)**2))
    local=2*weights*error/scale**2
    grad=np.zeros(24);grad[20:]=local.sum(axis=(0,1))
    if static:
        adj=np.linalg.solve(K.swapaxes(-1,-2),local[...,None])[...,0]
        pairs=[(adj,z,a)]
    else:
        lam=local.copy();drive=np.zeros_like(z)
        for t in range(len(a)-2,-1,-1):
            back=np.einsum('bji,bj->bi',C[t],lam[t+1])
            drive[t]=.01*back;lam[t]+=back
        initial=np.linalg.solve(K[0].swapaxes(-1,-2),lam[0,...,None])[...,0]
        pairs=[(drive[:-1],z[1:],a[:-1]),(initial[None],z[:1],a[:1])]
    for adj,position,activation in pairs:
        projection=adj@r
        grad[:8]+=np.sum(activation*projection,axis=(0,1))
        grad[8:16]-=np.sum(activation*projection*(position@r),axis=(0,1))
        grad[16:20]-=np.sum(adj*position,axis=(0,1))
    centers=np.r_[np.full(8,3.),np.full(8,2.),np.full(4,3.),mean]
    scales=np.r_[np.full(8,3.),np.full(8,2.),np.full(4,3.),scale]
    factors=np.r_[np.full(16,1/8),np.full(8,1/4)]
    if static:factors[16:20]=0
    delta=(parameters-centers)/scales
    loss+=penalty*float(np.sum(factors*delta**2))
    grad+=penalty*2*factors*delta/scales
    if not np.isfinite(loss) or not np.isfinite(grad).all():raise ValueError('Nonfinite AC-EPMSM objective')
    return loss,grad


def fit(a,y,weights,r,stats,settings,seed,validation=None,fixed_iterations=None):
    mean,scale=stats['mean'],stats['scale'];rng=np.random.default_rng(seed)
    initial=np.r_[3*np.exp(rng.normal(0,.1,8)),2*np.exp(rng.normal(0,.1,8)),np.full(4,3.),mean]
    bounds=[(0.,30.)]*16+[(.2,20.)]*4+list(zip(stats['lower'],stats['upper']))
    static_indices=np.r_[np.arange(16),np.arange(20,24)]
    def static_fun(x):
        p=initial.copy();p[static_indices]=x
        value,gradient=objective(p,a,y,weights,r,mean,scale,settings['lambda_prior'],True)
        return value,gradient[static_indices]
    pre=minimize(static_fun,initial[static_indices],jac=True,method='L-BFGS-B',bounds=[bounds[i] for i in static_indices],
                 options=dict(maxiter=settings['static_maxiter'],ftol=1e-10,gtol=1e-6,maxls=40))
    initial[static_indices]=pre.x
    history=[];best=(float('inf'),0,initial.copy())
    def score(p):
        va,vy,vw,groups=validation
        q=rollout(va,p,r)[0]
        error=np.where(vw>0,(q-vy)/scale,0.)
        scores=[]
        for group in np.unique(groups):
            ix=groups==group
            scores.append(np.sqrt(np.sum(vw[:,ix]*error[:,ix]**2,axis=(0,1))/np.sum(vw[:,ix],axis=(0,1))))
        return float(np.mean(scores))
    def callback(p):
        nonlocal best
        iteration=len(history)+1
        loss=objective(p,a,y,weights,r,mean,scale,settings['lambda_prior'])[0]
        value=score(p) if validation is not None else None
        history.append(dict(iteration=iteration,training_objective=loss,validation_standardized_rmse=value))
        if value is not None and value<best[0]:best=(value,iteration,p.copy())
        if iteration==1 or iteration%25==0:print(f'AC seed={seed} iteration={iteration} loss={loss:.5f} val={value}',flush=True)
    maximum=settings['dynamic_maxiter'] if fixed_iterations is None else fixed_iterations
    result=minimize(lambda p:objective(p,a,y,weights,r,mean,scale,settings['lambda_prior']),initial,
        jac=True,method='L-BFGS-B',bounds=bounds,callback=callback,
        options=dict(maxiter=maximum,ftol=1e-10,gtol=1e-6,maxls=40))
    if not history:callback(result.x)
    p=best[2] if validation is not None else result.x
    info=dict(seed=seed,static_iterations=int(pre.nit),static_success=bool(pre.success),static_message=str(pre.message),
        dynamic_iterations=int(result.nit),dynamic_success=bool(result.success),dynamic_message=str(result.message),
        best_iteration=best[1] if validation is not None else int(result.nit),
        best_validation_standardized_rmse=best[0] if validation is not None else None,
        parameters=p.tolist(),boundary_hits=[i for i,(lo,hi) in enumerate(bounds) if min(p[i]-lo,hi-p[i])<1e-5])
    return p,history,info


class ACQDecoder:
    """Frozen offline EMG inference. No angle/velocity inputs or recalibration."""
    def __init__(self,parameters,r,baseline,reference,channel_names):
        self.parameters=np.array(parameters,float);self.r=np.array(r,float)
        self.baseline=np.array(baseline,float);self.reference=np.array(reference,float)
        self.channel_names=list(channel_names)
        if self.parameters.shape!=(24,) or self.r.shape!=(4,8) or np.any(self.reference<=self.baseline):
            raise ValueError('Invalid AC-EPMSM-Q bundle')

    def predict_trial(self,signal,time,edge_valid,channel_names):
        from ..features import window_plan,extract_features
        time=np.asarray(time);signal=np.asarray(signal)
        if len(set(channel_names))!=len(channel_names) or len(signal)!=len(time):raise ValueError('Invalid named EMG input')
        signal=signal[:,[list(channel_names).index(n) for n in self.channel_names]]
        plan=window_plan(signal,edge_valid,np.zeros((len(signal),4)),400,20)
        starts=plan['starts'][plan['keep']];indices=starts+399
        q=np.empty((len(starts),4))
        if len(starts):
            rms=extract_features(signal,starts,400,['RMS']);u=np.maximum(0,(rms-self.baseline)/(self.reference-self.baseline))
            activation=np.column_stack([u[:,:2].mean(1),u[:,2:4].mean(1),u[:,4:]])
            breaks=(np.diff(starts)!=20)|(~np.isclose(np.diff(time[indices]),.01,rtol=1e-5,atol=1e-7))
            for ix in np.split(np.arange(len(starts)),np.flatnonzero(breaks)+1):
                q[ix]=rollout(activation[ix,None,:],self.parameters,self.r)[0][:,0]
        return dict(q_prediction_rad=q,t=time[indices],start_index=starts,label_index=indices,valid_window_mask=plan['keep'])


def load_decoder(path,seed=42):
    with np.load(path,allow_pickle=False) as z:
        if z['schema'].item()!='tum-ac-epmsm-q-v1' or z['angle_unit'].item()!='rad':raise ValueError('Unsupported bundle')
        config=json.loads(z['config_json'].item());index=z['seeds'].tolist().index(seed)
        return ACQDecoder(z['parameters'][index],z['R'],z['b'],z['s'],[c['name'] for c in config['channels']])
