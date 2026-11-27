"""Validated paired TUM trials and frozen repeat-level train/validation/test splits."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from src.visualization.emg.data import EmgData
from src.motion_reconstruction.paths import PROJECT
from src.motion_reconstruction.tum_native.emg_alignment import ANGLE_POLICY, aligned_angles
from src.motion_reconstruction.tum_native.schema import SCHEMA, Q_NAMES, canonical_hash, sha256
from .features import extract_features, sample_counts, window_plan, REASONS, validate_features,validate_feature_parameters,feature_channel_indices
from .velocity import aligned_velocity
from .decoding import decoding_mode

SPLITS = {'train': 1, 'validation': 2, 'test': 3}


def project_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT/path).resolve()


def validate_config(config):
    from .neural_inputs import validate_input_options
    validate_input_options(config)
    if config.get('input_representation') is not None and config.get('model')!='cnn_lstm':
        raise ValueError('input_representation is currently a CNN-LSTM option')
    if config.get('channel_masking') is not None and config.get('model')!='cnn_lstm':
        raise ValueError('channel_masking is currently supported only by CNN-LSTM')
    if config.get('model') in ('ridge', 'nmf_ridge'):
        config['features'] = list(validate_features(config.get('features')))
        parameters=validate_feature_parameters(config['features'],config.get('feature_parameters'))
        if parameters or 'feature_parameters' in config:config['feature_parameters']=parameters
    if (config.get('schema') != 'tum-motion-decoding-config-v1' or config.get('model') not in ('ridge','cnn_lstm','nmf_ridge')
            or config.get('target') not in ('angle','velocity') or not 1 <= config.get('subject', 0) <= 6):
        raise ValueError('Expected a supported motion decoder and subject in 1..6')
    if config.get('selection_strategy') != 'bidirectional_repeat_cv':
        raise ValueError('Expected bidirectional repeat-level cross-validation')
    if config['target'] == 'velocity' and config.get('derivative') != dict(sample_rate_hz=500.,window_samples=51,polyorder=3):
        raise ValueError('Expected fixed 500 Hz, 51-sample cubic SG derivative')
    if (config.get('use_edge_valid') is not True or config.get('filter_by_relative_valid') is not False
            or config.get('alignment_policy') != ANGLE_POLICY or config.get('extra_delay_ms') != 0
            or config.get('postprocessing') != 'none' or config.get('trial_weighting') != 'equal_total_weight'
            or config.get('standardization') != 'training_mean_std'):
        raise ValueError('Unsupported filtering, delay, standardization or weighting policy')
    decoding_mode(config)
    targets=config.get('targets')
    if not isinstance(targets,list) or not targets or any(t not in Q_NAMES[3:] for t in targets) or len(set(targets))!=len(targets):
        raise ValueError('targets must be a nonempty unique subset of native distal coordinates')
    channels = config.get('channels', [])
    if len(channels) != 10 or len({c['name'] for c in channels}) != 10 or len({c['bipolar_index_1based'] for c in channels}) != 10:
        raise ValueError('Expected ten distinct named bipolar channels')
    feature_channel_indices(config)
    sample_counts(config['sample_rate_hz'], config['window_ms'], config['step_ms'])
    if config['model'] in ('ridge','nmf_ridge'):
        lambdas = np.asarray(config.get('lambdas', []), float)
        if lambdas.ndim != 1 or not len(lambdas) or not np.isfinite(lambdas).all() or np.any(lambdas <= 0) or len(np.unique(lambdas)) != len(lambdas):
            raise ValueError('Expected distinct positive Ridge candidates')
    tasks, trials = set(), set()
    for row in config.get('cohort', []):
        if row['task'] in tasks or not 1 <= row['task'] <= 30:
            raise ValueError('Duplicate or non-motion task in cohort')
        tasks.add(row['task'])
        for split in SPLITS:
            trial = row.get(split)
            if trial is None and config.get('allow_missing_repeats') is True:
                continue
            if not isinstance(trial, int) or trial <= 0 or trial in trials:
                raise ValueError('Duplicate trial across splits or invalid trial identifier')
            trials.add(trial)
        if not any(row.get(s) is not None for s in SPLITS):
            raise ValueError('Task has no available paired records')
    if not tasks:
        raise ValueError('Empty cohort')
    plots=config.get('visualization_tasks')
    if plots is not None:
        paired={r['task'] for r in config['cohort'] if r.get('train') is not None and r.get('test') is not None}
        if not isinstance(plots,list) or len(plots)!=6 or len(set(plots))!=6 or not set(plots)<=paired:
            raise ValueError('Expected six prespecified paired visualization tasks')


class SourceTracker:
    """Hash and verify read-only inputs, including shared model/manifest files."""
    def __init__(self):
        self.files = {}

    def register(self, path):
        path = Path(path).resolve()
        key = str(path)
        stat = path.stat()
        if key not in self.files:
            self.files[key] = dict(sha256=sha256(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        elif (stat.st_size, stat.st_mtime_ns) != (self.files[key]['bytes'], self.files[key]['mtime_ns']):
            raise ValueError(f'Input changed during loading: {path}')
        return self.files[key]['sha256']

    def verify(self):
        for name, expected in self.files.items():
            path = Path(name)
            if sha256(path) != expected['sha256']:
                raise ValueError(f'Input changed during training: {path}')


@dataclass
class TrialSamples:
    key: str
    split: str
    subject: int
    task: int
    trial: int
    repeat: int
    description: str
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    time: np.ndarray
    time_relative: np.ndarray
    start_indices: np.ndarray
    label_indices: np.ndarray
    flags: np.ndarray
    relative_valid: np.ndarray
    candidates: list
    metadata: dict
    signal: np.ndarray = None
    feature_frames: np.ndarray = None
    sequence_indices: np.ndarray = None


def load_trial(config, row, split, tracker, representation='features'):
    if representation not in ('features','waveform','feature_sequence'):
        raise ValueError('Unknown input representation')
    subject, number = config['subject'], row[split]
    key = f'subj_{subject:03d}/trial_{number:03d}'
    emg_path = project_path(config['emg_root'])/f'subj_{subject:03d}'/f'trial_{number:03d}'/'emg_preprocessed.npz'
    directory = project_path(config['reconstruction_root'])/f'subj_{subject:03d}'/'trials'/f'trial_{number:03d}'
    label_path, report_path = directory/'emg_aligned_native.npz', directory/'report.json'
    model_path, native_path = directory.parents[1]/'model.json', directory/'reconstruction.npz'
    for path in [emg_path, label_path, report_path, model_path, native_path, emg_path.parent/'report.json', emg_path.parents[2]/'manifest.json']:
        tracker.register(path)
    emg = EmgData(emg_path)
    if tracker.register(emg_path) != emg.report.get('output_sha256'):
        raise ValueError(f'Preprocessed EMG hash does not match its report: {key}')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    model = json.loads(model_path.read_text(encoding='utf-8'))
    job = report['job']
    if (emg.subject != subject or emg.trial != number or emg.task != row['task']
            or job['task'] != row['task'] or job['trial'] != number or job['repeat'] != SPLITS[split]
            or model.get('subject') != f'subj_{subject:03d}' or report.get('schema') != SCHEMA
            or model.get('schema') != SCHEMA or report['model_hash'] != canonical_hash(model)):
        raise ValueError(f'Trial identity, repeat, model or schema mismatch: {key}')
    if split != 'train' and (report.get('role') != 'evaluation' or number in model.get('calibration_trial_ids', [])):
        raise ValueError(f'Calibration/reference trial cannot enter validation/test: {key}')
    if emg.version != Path(config['emg_root']).name or emg.diagnostic or not np.isclose(emg.fs, config['sample_rate_hz']):
        raise ValueError(f'Unexpected EMG version, diagnostic status or rate: {key}')
    sync = report['sync']
    if sync.get('status') != 'duration_validated_pulse_candidate' or sync.get('angle_policy') != ANGLE_POLICY:
        raise ValueError(f'Run --realign-emg-only before decoding: {key}')
    if tracker.register(label_path) != sync.get('aligned_npz_sha256'):
        raise ValueError(f'Aligned label hash does not match report: {key}')
    source_emg = project_path(str(emg.arrays['source'].item()))
    source_motion = project_path(report['source'])
    expected_emg = source_motion.parent.parent/'EMG'/source_motion.name
    emg_hash = tracker.register(source_emg)
    if (source_emg != expected_emg.resolve() or emg_hash != sync.get('emg_source_sha256')
            or emg_hash != str(emg.arrays['source_sha256'].item())
            or tracker.register(source_motion) != report['source_sha256']):
        raise ValueError(f'Raw source identity/hash mismatch: {key}')
    order = []
    for channel in config['channels']:
        if channel['name'] not in emg.names:
            raise ValueError(f'Missing channel {channel["name"]}: {key}')
        index = emg.names.index(channel['name'])
        if int(emg.arrays['bipolar_indices_1based'][index]) != channel['bipolar_index_1based']:
            raise ValueError(f'Bipolar index/name mismatch: {key}')
        order.append(index)
    with np.load(label_path, allow_pickle=False) as z:
        if (z['schema'].item() != SCHEMA or z['angle_policy'].item() != ANGLE_POLICY
                or z['angle_unit'].item() != 'rad' or z['q_names'].tolist() != Q_NAMES
                or not np.array_equal(z['t'], emg.time)):
            raise ValueError(f'Label columns, units, policy or clock mismatch: {key}')
        q, flags, relative = z['q'], z['flags'], z['relative_valid']
        if (q.shape != (len(emg.time), 7) or flags.shape != q.shape or relative.shape != q.shape
                or relative.dtype != np.bool_ or not np.issubdtype(flags.dtype, np.integer)
                or z['finite_valid'].dtype != np.bool_ or not np.array_equal(z['finite_valid'], np.isfinite(q))):
            raise ValueError(f'Invalid label shapes or finite masks: {key}')
    with np.load(native_path, allow_pickle=False) as z:
        if (z['schema'].item() != SCHEMA or z['q_names'].tolist() != Q_NAMES
                or z['angle_unit'].item() != 'rad' or z['time_unit'].item() != 's'):
            raise ValueError(f'Native angle schema or units mismatch: {key}')
        native_t, native_q, native_flags = z['t'], z['q'], z['flags']
        expected = aligned_angles(native_t, native_q, native_flags, emg.time, sync)
    for name, values in [('q', q), ('flags', flags), ('relative_valid', relative)]:
        if not np.array_equal(expected[name], values, equal_nan=True):
            raise ValueError(f'Saved alignment differs from native reconstruction ({name}): {key}')
    signal_field=config.get('emg_signal','emg_bandpass')
    if signal_field=='emg_normalized':
        required={'normalization_max_uV','normalization_unit','normalization_task_ids'}
        if not required.issubset(emg.arrays) or str(emg.arrays['normalization_unit'].item())!='dimensionless':
            raise ValueError(f'Missing normalized-envelope provenance: {key}')
        scales=np.asarray(emg.arrays['normalization_max_uV'])
        if scales.shape!=(len(emg.names),) or not np.isfinite(scales[order]).all() or np.any(scales[order]<=0):
            raise ValueError(f'Invalid preprocessing normalization scales: {key}')
    signal = np.asarray(emg.arrays[signal_field][:, order], np.float64)
    columns=[Q_NAMES.index(name) for name in config['targets']]
    targets = np.asarray(q[:, columns], np.float64)
    derivative_stats = None
    if config['target'] == 'velocity':
        targets, flags, relative, derivative_stats = aligned_velocity(
            native_t,native_q[:,columns],native_flags[:,columns],emg.time,sync,config['derivative'])
    else:
        flags, relative = flags[:,columns], relative[:,columns]
    window, step = sample_counts(emg.fs, config['window_ms'], config['step_ms'])
    validity_targets=config.get('window_validity_targets')
    window_targets=(np.asarray(q[:,[Q_NAMES.index(name) for name in validity_targets]],np.float64)
                    if validity_targets is not None else targets)
    plan = window_plan(signal, emg.edge_valid, window_targets, window, step)
    frames=sequence_indices=None
    reason_names=REASONS
    if representation=='feature_sequence':
        from .feature_sequence import build_sequences
        plan,frames,sequence_indices=build_sequences(signal,emg.edge_valid,targets,emg.time,
                                                     window,step,config['sequence_length'],config['features'],config.get('feature_parameters'))
        reason_names={**REASONS,8:'incomplete_feature_history_or_clock_gap'}
    elif representation=='waveform' and window!=400:
        clock_bad=~np.isclose(np.diff(emg.time),1/emg.fs,atol=1e-7,rtol=1e-5)
        prefix=np.r_[0,np.cumsum(clock_bad,dtype=np.int64)]
        gaps=(prefix[plan['stops']-1]-prefix[plan['starts']])>0
        plan['reasons'][gaps] |= 8
        plan['keep']=plan['reasons']==0
        reason_names={**REASONS,8:'input_clock_gap'}
    keep, reasons = plan['keep'], plan['reasons']
    if not keep.any():
        raise ValueError(f'No usable windows in fixed trial: {key}')
    starts, labels = plan['starts'][keep], plan['labels'][keep]
    candidates = []
    for start, stop, label, reason in zip(plan['starts'], plan['stops'], plan['labels'], reasons):
        candidates.append(dict(subject=subject, task=row['task'], trial=number, repeat=job['repeat'], split=split,
            start_index=int(start), stop_index_exclusive=int(stop), label_index=int(label),
            start_s=float(emg.time[start]), target_s=float(emg.time[label]), kept=bool(reason == 0),
            reason_bits=int(reason), reasons=';'.join(text for bit, text in reason_names.items() if reason & bit)))
    metadata = dict(key=key, split=split, subject=subject, task=row['task'], trial=number, repeat=job['repeat'],
        motion_role=report['role'], description=emg.task_description, input= str(emg_path), labels=str(label_path),
        native=str(native_path), model=str(model_path), channel_source_indices=order,
        model_hash=report['model_hash'], motion_fingerprint=report['fingerprint'], alignment_policy=ANGLE_POLICY,
        candidates=len(keep), kept=int(keep.sum()), excluded=int((~keep).sum()),
        exclusion_counts_overlapping={text:int(np.count_nonzero(reasons & bit)) for bit,text in reason_names.items()},
        retained_relative_valid_fraction=relative[labels].mean(0).tolist(),
        target=config['target'],target_unit='rad/s' if config['target']=='velocity' else 'rad',
        derivative_segments=derivative_stats,
        target_range_display=np.rad2deg(np.ptp(targets[labels], axis=0)).tolist(),
        absolute_target_percentiles_display=np.percentile(abs(np.rad2deg(targets[labels])),[50,95,99,100],axis=0).tolist())
    if validity_targets is not None:metadata['window_validity_targets']=list(validity_targets)
    if signal_field=='emg_normalized':
        metadata.update(emg_signal=signal_field,input_signal_kind='normalized_envelope',input_unit='dimensionless',
            preprocessing_normalization_scope=emg.scope,
            normalization_max_uV=np.asarray(emg.arrays['normalization_max_uV'])[order].tolist(),
            normalization_task_ids=np.asarray(emg.arrays['normalization_task_ids']).tolist())
    if representation=='feature_sequence':
        metadata.update(input_representation=representation,sequence_length=config['sequence_length'],
                        input_history_ms=config['window_ms']+(config['sequence_length']-1)*config['step_ms'])
    elif representation=='waveform' and window!=400:
        metadata.update(input_representation=representation,window_samples=window,input_history_ms=config['window_ms'])
    feature_signal = signal
    if representation == 'features' and 'feature_channels' in config:
        feature_signal = signal[:, feature_channel_indices(config)]
        metadata['feature_channels'] = list(config['feature_channels'])
    return TrialSamples(key, split, subject, row['task'], number, job['repeat'], emg.task_description,
        (extract_features(feature_signal, starts, window, config.get('features'),config.get('feature_parameters')) if representation=='features'
         else np.empty((len(starts),0),dtype=np.float32)), targets[labels], np.repeat(key, len(starts)),
        emg.time[labels], emg.time[labels]-emg.time[0], starts, labels,
        flags[labels], relative[labels], candidates, metadata,
        signal.astype(np.float32) if representation=='waveform' else None,frames,sequence_indices)


def load_trials(config, splits, tracker, representation='features'):
    validate_config(config)
    result = []
    for split in splits:
        if split not in SPLITS:
            raise ValueError(f'Unknown split: {split}')
        for row in config['cohort']:
            if row.get(split) is None:continue
            trial = load_trial(config, row, split, tracker,representation)
            result.append(trial)
            print(f'{split}: {trial.key}, Task {trial.task}, {len(trial.x)} windows', flush=True)
    return result


def stacked(trials):
    if not trials or len({t.key for t in trials}) != len(trials):
        raise ValueError('Empty or duplicated trial collection')
    return (np.concatenate([t.x for t in trials]), np.concatenate([t.y for t in trials]),
            np.concatenate([t.groups for t in trials]))
