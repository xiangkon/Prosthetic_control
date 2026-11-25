"""Export finite native angles without using quality flags as a value mask."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from .anchored_quality import REJECT
from .schema import SCHEMA, Q_NAMES, canonical_hash, sha256, write_json
from ..common.emg_sync import read_emg_clock, infer_pulse_alignment, resample_estimates

ANGLE_POLICY = 'finite_angles_v1'
MAX_GAP_S = .01


def aligned_angles(t, q, flags, emg_time, sync):
    t, q, flags, emg_time = map(np.asarray, (t, q, flags, emg_time))
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or q.shape != (len(t), 7) or flags.shape != q.shape or not np.issubdtype(flags.dtype, np.integer)):
        raise ValueError('Invalid native angle clock, columns or quality flags')
    if emg_time.ndim != 1 or len(emg_time) < 2 or not np.isfinite(emg_time).all() or np.any(np.diff(emg_time) <= 0):
        raise ValueError('Invalid EMG clock')
    offset, scale = float(sync['offset_s']), float(sync.get('clock_scale', 1))
    if not np.isfinite([offset, scale]).all() or scale <= 0:
        raise ValueError('Invalid pulse alignment offset or clock scale')
    # Quality is descriptive: only genuinely non-finite source angles are missing.
    values = np.where(np.isfinite(q), q, np.nan)
    aligned, aligned_flags = resample_estimates(t, values, flags, (emg_time-offset)/scale, MAX_GAP_S)
    finite = np.isfinite(aligned)
    return dict(t=emg_time, q=aligned, flags=aligned_flags, finite_valid=finite,
        relative_valid=finite & ((aligned_flags & REJECT) == 0),
        q_names=np.array(Q_NAMES), schema=np.array(SCHEMA), angle_unit=np.array('rad'),
        angle_policy=np.array(ANGLE_POLICY), max_gap_s=np.array(MAX_GAP_S))


def alignment_metadata(sync, payload, path):
    return dict(sync, angle_policy=ANGLE_POLICY, max_gap_s=MAX_GAP_S,
        aligned_finite_fraction=payload['finite_valid'].mean(0).tolist(),
        aligned_relative_valid_fraction=payload['relative_valid'].mean(0).tolist(),
        aligned_npz_sha256=sha256(path))


def alignment_is_current(output, report):
    path = Path(output)/'emg_aligned_native.npz'
    sync = report.get('sync', {})
    if sync.get('angle_policy') != ANGLE_POLICY or not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            marker = z['angle_policy'].item() == ANGLE_POLICY and 'finite_valid' in z.files
        return marker and sync.get('aligned_npz_sha256') == sha256(path)
    except (OSError, ValueError, KeyError):
        return False


def refresh_alignment(output, fingerprint=None):
    """Re-export an existing reconstruction; back up only replaced label/report."""
    output = Path(output).resolve()
    if output.parent.name != 'trials' or not output.name.startswith('trial_') or not output.parents[1].name.startswith('subj_'):
        raise ValueError('Expected subject/trials/trial directory')
    report_path = output/'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    model = json.loads((output.parents[1]/'model.json').read_text(encoding='utf-8'))
    if (report.get('schema') != SCHEMA or model.get('schema') != SCHEMA
            or report.get('model_hash') != canonical_hash(model)
            or (fingerprint is not None and report.get('fingerprint') != fingerprint)):
        raise ValueError('Existing reconstruction does not match the frozen native model/runtime')
    source = Path(report['source']).resolve()
    emg_source = source.parent.parent/'EMG'/source.name
    if sha256(source) != report.get('source_sha256'):
        raise ValueError('Original motion source hash changed')
    emg_hash = sha256(emg_source)
    sync = report.get('sync', {})
    if sync.get('emg_source_sha256') not in (None, emg_hash):
        raise ValueError('Original EMG source hash changed')
    if alignment_is_current(output, report):
        return False
    with np.load(output/'reconstruction.npz', allow_pickle=False) as z:
        if (z['schema'].item() != SCHEMA or z['angle_unit'].item() != 'rad'
                or z['time_unit'].item() != 's' or z['q_names'].tolist() != Q_NAMES):
            raise ValueError('Native reconstruction schema, units or angle columns differ')
        t, q, flags = z['t'], z['q'], z['flags']
    label_path = output/'emg_aligned_native.npz'
    metadata = sync.get('metadata', {})
    if sync.get('status') == 'duration_validated_pulse_candidate' and label_path.is_file() and metadata:
        # Reuse the original checked pulse mapping and exact raw EMG clock.
        with np.load(label_path, allow_pickle=False) as z:
            emg_time = z['t']
        expected = metadata['start_s'] + np.arange(metadata['samples'])*metadata['dt_s']
        if not np.array_equal(emg_time, expected):
            raise ValueError('Saved EMG time differs from its recorded raw clock')
    else:
        emg_time, pulse, metadata = read_emg_clock(emg_source)
        sync = dict(infer_pulse_alignment(emg_time, pulse, t), metadata=metadata, emg_source_sha256=emg_hash)
    payload = aligned_angles(t, q, flags, emg_time, sync)
    updated = deepcopy(report)
    with TemporaryDirectory(prefix='.emg-alignment-', dir=output) as temporary:
        staging = Path(temporary)
        np.savez_compressed(staging/label_path.name, **payload)
        updated['sync'] = alignment_metadata(dict(sync, emg_source_sha256=emg_hash,
            alignment_updated_utc=datetime.now(timezone.utc).isoformat()), payload, staging/label_path.name)
        write_json(staging/report_path.name, updated)
        backup_root = output.parents[2]/'_backups/emg_alignment'/output.parents[1].name/output.name
        number = 1
        while (backup_root/f'backup_{number:03d}').exists():
            number += 1
        backup = backup_root/f'backup_{number:03d}'
        backup.mkdir(parents=True)
        originals = [p for p in (label_path, report_path) if p.exists()]
        for p in originals:
            shutil.copy2(p, backup/p.name)
        try:
            os.replace(staging/label_path.name, label_path)
            os.replace(staging/report_path.name, report_path)
        except OSError:
            for p in originals:
                shutil.copy2(backup/p.name, p)
            if label_path not in originals and label_path.exists():
                label_path.unlink()
            raise
    return True
