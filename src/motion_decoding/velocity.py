"""Offline SG derivatives on native finite segments, then pulse-clock alignment."""
import numpy as np
from scipy.signal import savgol_filter

from src.motion_reconstruction.common.emg_sync import resample_estimates
from src.motion_reconstruction.tum_native.anchored_quality import REJECT


def native_velocity(t, q, flags, sample_rate_hz=500., window_samples=51, polyorder=3):
    t, q, flags = np.asarray(t, float), np.asarray(q, float), np.asarray(flags)
    if (t.ndim != 1 or len(t) < 2 or q.ndim != 2 or len(q) != len(t)
            or flags.shape != q.shape or not np.issubdtype(flags.dtype, np.integer)
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or sample_rate_hz <= 0 or window_samples % 2 != 1 or not 1 <= polyorder < window_samples):
        raise ValueError('Invalid native derivative clock, dimensions or SG parameters')
    dt = 1./sample_rate_hz
    breaks = ~np.isclose(np.diff(t), dt, atol=1e-9, rtol=1e-5)
    if np.any(np.diff(t)[breaks] < dt*1.5):
        raise ValueError('Native derivative requires a uniform clock within segments')
    velocity = np.full(q.shape, np.nan)
    support_flags = np.zeros(q.shape, np.uint16)
    half = window_samples//2
    segment_stats = []
    for column in range(q.shape[1]):
        finite = np.isfinite(q[:,column])
        starts = np.flatnonzero(finite & np.r_[True, ~finite[:-1] | breaks])
        stops = np.flatnonzero(finite & np.r_[~finite[1:] | breaks, True])+1
        lengths = []
        for start, stop in zip(starts, stops):
            lengths.append(int(stop-start))
            if stop-start < window_samples:
                continue
            derivative = savgol_filter(q[start:stop,column], window_samples, polyorder, deriv=1, delta=dt)
            velocity[start+half:stop-half,column] = derivative[half:-half]
            support_flags[start+half:stop-half,column] = np.bitwise_or.reduce(
                np.lib.stride_tricks.sliding_window_view(flags[start:stop,column],window_samples),axis=1)
        segment_stats.append(dict(segments=len(lengths),short_segments=sum(n < window_samples for n in lengths),
            native_finite_samples=int(finite.sum()),derivative_finite_samples=int(np.isfinite(velocity[:,column]).sum())))
    return velocity, support_flags, segment_stats


def aligned_velocity(t, q, flags, emg_time, sync, settings):
    velocity, support_flags, stats = native_velocity(t,q,flags,**settings)
    offset, scale = float(sync['offset_s']), float(sync.get('clock_scale',1.))
    if not np.isfinite([offset,scale]).all() or scale <= 0:
        raise ValueError('Invalid velocity clock mapping')
    # d q / d t_emg = (d q / d t_native) / clock_scale.
    aligned, aligned_flags = resample_estimates(t,velocity/scale,support_flags,
                                               (np.asarray(emg_time)-offset)/scale,max_gap_s=.01)
    relative_valid = np.isfinite(aligned) & ((aligned_flags & REJECT) == 0)
    return aligned, aligned_flags, relative_valid, stats
