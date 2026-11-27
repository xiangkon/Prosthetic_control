"""Configurable trailing-window EMG features, without crossing trial/window edges."""
import math
from numbers import Real
import numpy as np

DEFAULT_FEATURES = ('RMS', 'MAV', 'WL')
SUPPORTED_FEATURES = DEFAULT_FEATURES + ('DLD','RSM4','WAMP')


def validate_features(features=None):
    """Return a nonempty, ordered selection of distinct supported features."""
    if features is None:
        return DEFAULT_FEATURES
    if (not isinstance(features, (list, tuple)) or not features
            or any(not isinstance(name, str) or name not in SUPPORTED_FEATURES for name in features)
            or len(set(features)) != len(features)):
        raise ValueError('Expected distinct feature names selected from '+', '.join(SUPPORTED_FEATURES))
    return tuple(features)


def validate_feature_parameters(features,parameters=None):
    """Resolve explicit numerical policies; WAMP needs a user-specified threshold."""
    features=validate_features(features)
    parameters={} if parameters is None else parameters
    allowed={'DLD':{'epsilon'},'RSM4':{'power_lambda'},'WAMP':{'threshold'}}
    if not isinstance(parameters,dict) or any(k not in allowed for k in parameters):
        raise ValueError('feature_parameters supports only DLD, RSM4 and WAMP')
    for kind,values in parameters.items():
        if not isinstance(values,dict) or set(values)-allowed[kind]:
            raise ValueError(f'Unknown {kind} feature parameter')
    def number(value,name,positive):
        if (isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value)
                or (value<=0 if positive else value<0)):
            raise ValueError(f'{name} must be finite and '+('positive' if positive else 'nonnegative'))
        return float(value)
    resolved={}
    for kind in features:
        values=parameters.get(kind,{})
        if kind=='DLD':resolved[kind]=dict(epsilon=number(values.get('epsilon',1e-12),'DLD epsilon',True))
        elif kind=='RSM4':
            power=values.get('power_lambda')
            resolved[kind]=dict(power_lambda=None if power is None else number(power,'RSM4 power_lambda',True))
        elif kind=='WAMP':
            if 'threshold' not in values:raise ValueError('WAMP requires feature_parameters.WAMP.threshold in input amplitude units')
            resolved[kind]=dict(threshold=number(values['threshold'],'WAMP threshold',False))
    return resolved

EDGE_INVALID = 1
INPUT_NONFINITE = 2
TARGET_NONFINITE = 4
REASONS = {EDGE_INVALID: 'emg_edge_invalid', INPUT_NONFINITE: 'emg_nonfinite',
           TARGET_NONFINITE: 'target_nonfinite_or_outside_supported_range'}


def sample_counts(fs, window_ms, step_ms):
    values = np.array([fs*window_ms/1000, fs*step_ms/1000], float)
    if not np.isfinite(values).all() or np.any(values < 1) or not np.allclose(values, np.rint(values), atol=1e-9, rtol=0):
        raise ValueError('Window and step must be positive integer sample counts')
    return tuple(int(v) for v in np.rint(values))


def window_plan(signal, edge_valid, targets, window, step):
    signal, edge_valid, targets = map(np.asarray, (signal, edge_valid, targets))
    n = len(signal)
    if (signal.ndim != 2 or targets.ndim!=2 or len(targets)!=n or not 1<=targets.shape[1]<=4 or edge_valid.shape != (n,)
            or edge_valid.dtype != np.bool_ or window < 1 or step < 1):
        raise ValueError('Invalid input/target dimensions or window parameters')
    starts = np.arange(0, max(0, n-window+1), step, dtype=np.int64)
    stops = starts+window
    labels = stops-1
    def any_in_window(bad):
        prefix = np.r_[0, np.cumsum(bad, dtype=np.int64)]
        return prefix[stops]-prefix[starts] > 0
    reasons = np.zeros(len(starts), np.uint8)
    reasons[any_in_window(~edge_valid)] |= EDGE_INVALID
    reasons[any_in_window(~np.isfinite(signal).all(axis=1))] |= INPUT_NONFINITE
    reasons[~np.isfinite(targets[labels]).all(axis=1)] |= TARGET_NONFINITE
    return dict(starts=starts, stops=stops, labels=labels, reasons=reasons, keep=reasons == 0)


def extract_features(signal, starts, window, features=None, feature_parameters=None):
    """Concatenate selected feature blocks in selection order, then channel order."""
    features = validate_features(features)
    parameters=validate_feature_parameters(features,feature_parameters)
    signal = np.asarray(signal, dtype=np.float64)
    starts = np.asarray(starts)
    if signal.ndim != 2 or starts.ndim != 1 or not np.issubdtype(starts.dtype, np.integer):
        raise ValueError('Expected a signal matrix and integer start indices')
    if window < 1 or np.any(starts < 0) or np.any(starts+window > len(signal)):
        raise ValueError('Feature window outside recording')
    if (any(k in features for k in ('DLD','WAMP')) and window<2) or ('RSM4' in features and window<3):
        raise ValueError('DLD/WAMP need at least 2 samples; RSM4 needs at least 3')
    bad = np.r_[0, np.cumsum(~np.isfinite(signal).all(1), dtype=np.int64)]
    stops = starts+window
    if np.any(bad[stops]-bad[starts]):
        raise ValueError('Cannot compute features from non-finite input windows')
    # Invalid values outside the selected windows must not poison later sums.
    safe = np.where(np.isfinite(signal), signal, 0.)
    def prefix(values):
        return np.vstack([np.zeros((1, signal.shape[1])), np.cumsum(values, axis=0, dtype=np.float64)])
    blocks = []
    for kind in features:
        if kind == 'RMS':
            sq = prefix(safe*safe)
            blocks.append(np.sqrt(np.maximum(0, (sq[stops]-sq[starts])/window)))
        elif kind == 'MAV':
            absolute = prefix(abs(safe))
            blocks.append((absolute[stops]-absolute[starts])/window)
        elif kind == 'WL':
            difference = prefix(abs(np.diff(safe, axis=0)))
            blocks.append(np.maximum(0, difference[stops-1]-difference[starts]))
        elif kind == 'DLD':
            log_difference=prefix(np.log(np.maximum(abs(np.diff(safe,axis=0)),parameters[kind]['epsilon'])))
            blocks.append(np.exp((log_difference[stops-1]-log_difference[starts])/(window-1)))
        elif kind == 'RSM4':
            second=np.diff(safe,n=2,axis=0)
            squared=prefix(second*second)
            raw=np.sqrt(np.maximum(0,squared[stops-2]-squared[starts]))
            power=parameters[kind]['power_lambda']
            blocks.append(raw if power is None else np.power(raw,power)/power)
        elif kind == 'WAMP':
            counts=prefix(abs(np.diff(safe,axis=0))>parameters[kind]['threshold'])
            blocks.append(counts[stops-1]-counts[starts])
    result = np.column_stack(blocks)
    if not np.isfinite(result).all():
        raise ValueError('Feature extraction overflow')
    return result


def feature_channel_indices(config):
    """Select Ridge input channels while retaining full-channel window validation."""
    names = [c['name'] for c in config['channels']]
    selected = config.get('feature_channels', names)
    if 'feature_channels' in config and config.get('model') != 'ridge':
        raise ValueError('feature_channels is currently supported only by Ridge')
    if (not isinstance(selected, list) or not selected
            or any(not isinstance(n, str) or n not in names for n in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError('feature_channels must be nonempty unique configured channel names')
    return [names.index(n) for n in selected]


def feature_names(channels, features=None):
    return [f'{kind}_{name}' for kind in validate_features(features) for name in channels]
