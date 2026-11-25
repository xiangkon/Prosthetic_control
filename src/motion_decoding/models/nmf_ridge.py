"""Trial-weighted nonnegative synergy dictionary and supervised angle decoder."""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.optimize import nnls
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning

from .ridge import finite_matrix, trial_weights, weighted_ridge


@dataclass
class WeightedScaler:
    mean: np.ndarray
    scale: np.ndarray
    constant: np.ndarray

    @classmethod
    def fit(cls, x, weights):
        mean = weights @ x
        scale = np.sqrt(weights @ ((x - mean) ** 2))
        constant = scale <= np.finfo(float).eps * np.maximum(1., abs(mean))
        return cls(mean, np.where(constant, 1., scale), constant)

    def transform(self, x):
        return (x - self.mean) / self.scale

    def inverse(self, x):
        return x * self.scale + self.mean


def activation(x, rms_scale, dictionary):
    x = finite_matrix(x)
    if x.shape[1] != len(rms_scale) or np.any(x < 0):
        raise ValueError('Expected nonnegative RMS with the fitted channel order')
    v = x / rms_scale
    h = np.array([nnls(dictionary, row, maxiter=30*dictionary.shape[1])[0]
                  if np.any(row) else np.zeros(dictionary.shape[1]) for row in v])
    return h, v - h @ dictionary.T


def fit_dictionary(x, groups, rank, seed, max_iter=2000):
    x = finite_matrix(x)
    if np.any(x < 0):
        raise ValueError('NMF input must be nonnegative')
    weights = trial_weights(groups)
    scale = np.sqrt(weights @ (x*x))
    near_zero = scale <= 1e-12
    scale = np.where(near_zero, 1., scale)
    # Multiplication by sqrt(weight) implements the weighted Frobenius objective.
    a = (x / scale) * np.sqrt(weights[:, None])
    estimator = NMF(n_components=rank, init='random', random_state=seed,
                    solver='cd', beta_loss='frobenius', tol=1e-5,
                    max_iter=max_iter, alpha_W=0., alpha_H=0., l1_ratio=0.)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        estimator.fit_transform(a)
    dictionary = estimator.components_.T.copy()
    norms = np.linalg.norm(dictionary, axis=0)
    if not np.isfinite(dictionary).all() or np.any(norms <= 0):
        raise ValueError('NMF produced an invalid dictionary column')
    dictionary /= norms
    h, residual = activation(x, scale, dictionary)
    order = np.argsort(-np.sqrt(weights @ (h*h)), kind='stable')
    return scale, dictionary[:, order], h[:, order], dict(
        converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        iterations=int(estimator.n_iter_), max_iter=max_iter,
        near_zero_channels=np.flatnonzero(near_zero).tolist(),
        weighted_sse=float(weights @ np.sum(residual**2, axis=1)))


@dataclass
class NmfRidgeDecoder:
    rms_scale: np.ndarray
    dictionary: np.ndarray
    x_scaler: WeightedScaler
    y_scaler: WeightedScaler
    coefficient: np.ndarray
    intercept: np.ndarray
    baseline_rad: np.ndarray

    @classmethod
    def fit_regression(cls, x, y, groups, scale, dictionary, regularization, h=None):
        weights = trial_weights(groups)
        y = finite_matrix(y)
        if h is None:
            h, _ = activation(x, scale, dictionary)
        xs, ys = WeightedScaler.fit(h, weights), WeightedScaler.fit(y, weights)
        coef, intercept = weighted_ridge(xs.transform(h), ys.transform(y), weights, regularization)
        return cls(scale, dictionary, xs, ys, coef, intercept, weights @ y)

    def predict(self, x):
        h, _ = activation(x, self.rms_scale, self.dictionary)
        return self.predict_activation(h)

    def predict_activation(self, h):
        return self.y_scaler.inverse(self.x_scaler.transform(h) @ self.coefficient + self.intercept)


def save_models(path, models, seeds, targets, channels):
    fields = dict(schema=np.array('tum-nmf-ridge-angle-v1'), seeds=np.array(seeds),
                  label_names=np.array(targets), channel_names=np.array(channels), angle_unit=np.array('rad'))
    for i, model in enumerate(models):
        for name in ('rms_scale', 'dictionary', 'coefficient', 'intercept', 'baseline_rad'):
            fields[f'seed_{seeds[i]}_{name}'] = getattr(model, name)
        for kind in ('x_scaler', 'y_scaler'):
            for name in ('mean', 'scale', 'constant'):
                fields[f'seed_{seeds[i]}_{kind}_{name}'] = getattr(getattr(model, kind), name)
    np.savez_compressed(path, **fields)


def load_models(path):
    with np.load(path, allow_pickle=False) as z:
        if z['schema'].item() != 'tum-nmf-ridge-angle-v1':
            raise ValueError('Unsupported NMF model schema')
        models = []
        for seed in z['seeds']:
            prefix = f'seed_{seed}_'
            scalers = [WeightedScaler(*(z[prefix+kind+'_'+name].copy() for name in ('mean','scale','constant')))
                       for kind in ('x_scaler', 'y_scaler')]
            models.append(NmfRidgeDecoder(z[prefix+'rms_scale'].copy(), z[prefix+'dictionary'].copy(),
                *scalers, *(z[prefix+name].copy() for name in ('coefficient','intercept','baseline_rad'))))
    return models
