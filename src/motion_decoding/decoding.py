"""Shared decoding mode and label projection, without modifying input records."""
from copy import copy

MODES=('joint','independent')


def decoding_mode(config):
    mode=config.get('decoding_mode','joint')
    if mode not in MODES:raise ValueError('decoding_mode must be joint or independent')
    return mode


def project_trials(trials, columns):
    result=[]
    for trial in trials:
        projected=copy(trial)
        projected.y=trial.y[:,columns].copy()
        for field in ('flags','relative_valid'):
            if hasattr(trial,field):setattr(projected,field,getattr(trial,field)[:,columns].copy())
        result.append(projected)
    return result
