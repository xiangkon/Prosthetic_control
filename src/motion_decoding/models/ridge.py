"""Mean/std scaling and trial-weighted Ridge with an unpenalized intercept."""
from dataclasses import dataclass,field
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve


def finite_matrix(values):
    values = np.asarray(values, np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Expected a nonempty finite matrix')
    return values


def trial_weights(groups):
    groups = np.asarray(groups)
    if groups.ndim != 1 or not len(groups):
        raise ValueError('Expected nonempty trial identities')
    keys, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1./(len(keys)*counts[inverse])


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray
    constant: np.ndarray

    @classmethod
    def fit(cls, values):
        values = finite_matrix(values)
        mean, scale = values.mean(axis=0), values.std(axis=0)
        constant = scale <= np.finfo(float).eps*np.maximum(1., abs(mean))
        return cls(mean, np.where(constant, 1., scale), constant)

    def transform(self, values):
        values = finite_matrix(values)
        if values.shape[1] != len(self.mean):
            raise ValueError('Input dimensions differ from fitted standardizer')
        return (values-self.mean)/self.scale

    def inverse(self, values):
        return np.asarray(values)*self.scale+self.mean


def weighted_ridge(x, y, weights, regularization):
    x, y = finite_matrix(x), finite_matrix(y)
    weights = np.asarray(weights, float)
    if (len(x) != len(y) or weights.shape != (len(x),) or not np.isfinite(weights).all()
            or np.any(weights <= 0) or not np.isfinite(regularization) or regularization <= 0):
        raise ValueError('Invalid Ridge weights, targets or regularization')
    weights = weights/weights.sum()
    x_mean, y_mean = weights@x, weights@y
    centered_x, centered_y = x-x_mean, y-y_mean
    normal = centered_x.T@(weights[:, None]*centered_x)
    rhs = centered_x.T@(weights[:, None]*centered_y)
    coefficient = solve(normal+regularization*np.eye(x.shape[1]), rhs, assume_a='pos')
    intercept = y_mean-x_mean@coefficient
    return coefficient, intercept


@dataclass
class RidgeDecoder:
    x_scaler: Standardizer
    y_scaler: Standardizer
    coefficient: np.ndarray
    intercept: np.ndarray
    baseline_rad: np.ndarray
    regularization: float
    target: str = 'angle'
    decoding_mode: str = 'joint'
    feature_parameters: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, x, y, groups, regularization, target='angle'):
        if target not in ('angle','velocity'):
            raise ValueError('Unsupported decoder target')
        x, y = finite_matrix(x), finite_matrix(y)
        if len(x) != len(groups) or len(x) != len(y):
            raise ValueError('Mismatched sample identities')
        xs, ys = Standardizer.fit(x), Standardizer.fit(y)
        weights = trial_weights(groups)
        coefficient, intercept = weighted_ridge(xs.transform(x), ys.transform(y), weights, regularization)
        baseline = np.zeros(y.shape[1]) if target == 'velocity' else weights@y
        return cls(xs, ys, coefficient, intercept, baseline, float(regularization), target)

    def predict(self, x):
        return self.y_scaler.inverse(self.x_scaler.transform(x)@self.coefficient+self.intercept)

    def for_target(self,index):
        if self.decoding_mode!='independent':raise ValueError('Requires independent decoding mode')
        if not 0<=index<len(self.y_scaler.mean):raise IndexError('Decoder target index out of range')
        xs=Standardizer(self.x_scaler.mean.copy(),self.x_scaler.scale.copy(),self.x_scaler.constant.copy())
        ys=Standardizer(self.y_scaler.mean[index:index+1].copy(),self.y_scaler.scale[index:index+1].copy(),self.y_scaler.constant[index:index+1].copy())
        return type(self)(xs,ys,self.coefficient[:,index:index+1].copy(),self.intercept[index:index+1].copy(),
            self.baseline_rad[index:index+1].copy(),self.regularization[index:index+1].copy(),self.target,'independent',
            json.loads(json.dumps(self.feature_parameters)))

    @classmethod
    def fit_independent(cls,x,y,groups,regularizations,target='angle'):
        y=finite_matrix(y)
        if len(regularizations)!=y.shape[1]:raise ValueError('One lambda required for each target')
        models=[cls.fit(x,y[:,j:j+1],groups,value,target) for j,value in enumerate(regularizations)]
        ys=Standardizer(np.concatenate([m.y_scaler.mean for m in models]),
            np.concatenate([m.y_scaler.scale for m in models]),np.concatenate([m.y_scaler.constant for m in models]))
        return cls(models[0].x_scaler,ys,np.concatenate([m.coefficient for m in models],axis=1),
            np.concatenate([m.intercept for m in models]),np.concatenate([m.baseline_rad for m in models]),
            np.asarray(regularizations,float),target,'independent')

    def save(self, path, feature_names, label_names,feature_parameters=None):
        if feature_parameters is not None:self.feature_parameters=json.loads(json.dumps(feature_parameters,allow_nan=False))
        np.savez_compressed(path, schema=np.array(f'tum-ridge-{self.target}-model-v1'),
            x_mean=self.x_scaler.mean, x_scale=self.x_scaler.scale, x_constant=self.x_scaler.constant,
            y_mean=self.y_scaler.mean, y_scale=self.y_scaler.scale, y_constant=self.y_scaler.constant,
            coefficient=self.coefficient, intercept=self.intercept,
            regularization=np.array(self.regularization), feature_names=np.array(feature_names),
            label_names=np.array(label_names),target=np.array(self.target),decoding_mode=np.array(self.decoding_mode),
            feature_parameters_json=np.array(json.dumps(self.feature_parameters,sort_keys=True,allow_nan=False)),
            **({'baseline_rad_s':self.baseline_rad,'velocity_unit':np.array('rad/s')} if self.target=='velocity'
               else {'baseline_rad':self.baseline_rad,'angle_unit':np.array('rad')}))

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as z:
            target = str(z['target'].item()) if 'target' in z.files else 'angle'
            unit_key, unit = ('velocity_unit','rad/s') if target=='velocity' else ('angle_unit','rad')
            if target not in ('angle','velocity') or z['schema'].item() != f'tum-ridge-{target}-model-v1' or z[unit_key].item() != unit:
                raise ValueError('Unsupported decoder model')
            xs = Standardizer(z['x_mean'], z['x_scale'], z['x_constant'])
            ys = Standardizer(z['y_mean'], z['y_scale'], z['y_constant'])
            mode=str(z['decoding_mode'].item()) if 'decoding_mode' in z.files else 'joint'
            regularization=z['regularization'].copy() if mode=='independent' else float(z['regularization'])
            if mode not in ('joint','independent') or (mode=='independent' and regularization.shape!=(len(ys.mean),)):
                raise ValueError('Corrupt independent Ridge lambdas')
            result = cls(xs, ys, z['coefficient'], z['intercept'],
                         z['baseline_rad_s' if target=='velocity' else 'baseline_rad'], regularization,target,mode,
                         json.loads(z['feature_parameters_json'].item()) if 'feature_parameters_json' in z.files else {})
        if result.coefficient.shape != (len(xs.mean), len(ys.mean)) or result.intercept.shape != ys.mean.shape:
            raise ValueError('Corrupt decoder matrix dimensions')
        return result
