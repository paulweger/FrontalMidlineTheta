"""Every function the FINAL_CODE scripts use, copied from functions/ so this folder runs on its own."""
import numpy as np
import pickle
import os
import re
import glob
import gc
import csv
import shutil
import subprocess
import warnings
from pathlib import Path
import random
from scipy.signal import welch
from scipy.signal import spectrogram
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ttest_1samp
from scipy.stats import ttest_rel
from scipy.stats import gaussian_kde
from scipy.stats import t as _tdist
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import StratifiedTable
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.colors import to_rgba
from matplotlib.collections import LineCollection
from matplotlib.ticker import ScalarFormatter
import time
from openpyxl import Workbook
from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter


# ============================== from functions/functions.py ==============================

def compute_trial_spectra(encodingTimeSegment, fs=1024, nperseg=1024, noverlap=128,
                          f_min=1, f_max=200, sigma=3): 
    """
    Welch PSD for every trial of every channel, cropped to [f_min, f_max] Hz and
    Gaussian-smoothed along frequency.

    Parameters
    ----------
    encodingTimeSegment : ndarray [n_trials, time, n_channels]
    f_min, f_max        : frequency range to keep (Hz)
    sigma               : Gaussian smoothing along frequency (bins); 0 disables

    Returns
    -------
    freqs     : ndarray [n_freqs]                       cropped frequency axis
    trial_psd : ndarray [n_trials, n_freqs, n_channels] cropped, smoothed PSD
    """
    n_trials, _, n_channels = encodingTimeSegment.shape
    freqs = trial_psd = fmask = None

    for ch in range(n_channels):
        psds = []
        for t in range(n_trials):
            f, p = welch(encodingTimeSegment[t, :, ch], fs=fs, nperseg=nperseg, noverlap=noverlap)
            psds.append(p)

        if fmask is None:                       # set up axes on first channel
            fmask     = (f >= f_min) & (f <= f_max)
            freqs     = f[fmask]
            trial_psd = np.empty((n_trials, freqs.shape[0], n_channels))

        arr = np.array(psds)[:, fmask]          # [n_trials, n_freqs]
        trial_psd[:, :, ch] = gaussian_filter1d(arr, sigma=sigma, axis=1) if sigma else arr

    return freqs, trial_psd


def trial_exclusion(z_all, z_threshold):
    """
    Per-channel trial rejection: a trial is rejected for a channel if its z-score
    exceeds z_threshold (in absolute value) at any frequency bin.

    Parameters
    ----------
    z_all       : ndarray [n_trials, n_freqs, n_channels] — z-scored trial spectra
    z_threshold : max |z| above which a trial is rejected

    Returns
    -------
    keep_masks : ndarray [n_trials, n_channels] bool — True = clean
    n_rejected : ndarray [n_channels] int            — rejected trials per channel
    """
    max_z      = np.max(np.abs(z_all), axis=1)   # [n_trials, n_channels]
    keep_masks = max_z <= z_threshold
    n_rejected = np.sum(~keep_masks, axis=0)
    return keep_masks, n_rejected


def compute_spectrograms(segments, window_size = 256, overlap = 0.95, fft_size = 5*1024):
    """
    Compute spectrograms for multiple trials of a single channel
    """
    # Segment is (trials, samples in time) of one particular channel in time domain 
    Sxx_list = []
    for segment in segments:
        f, t, Sxx = spectrogram(
            segment, fs=1024, 
            nperseg=window_size,   
            noverlap=int(window_size * overlap),  
            nfft=fft_size  
        )
        Sxx_list.append(Sxx)
    return np.array(f), np.array(t), np.stack(Sxx_list, axis=-1)


def variable_freq_gaussian(spectrogram, freqs, kernel_A=0.85, kernel_p=0.8):
    """Frequency smoothing with a per-frequency Gaussian whose 95% FULL width grows as
    ``kernel_A * f**kernel_p`` Hz — sub-linear, so the kernel is wider at high frequencies but
    much gentler than constant-Q (which is ``f**1``). Approximate widths for A=0.85, p=0.8:
    ~2.6 Hz @ 4 Hz, ~11 Hz @ 25 Hz, ~25 Hz @ 65 Hz, ~47 Hz @ 150 Hz.

    `spectrogram` is [n_freqs, ...] (frequency = axis 0); `freqs` is the matching [n_freqs] Hz axis.
    Each output frequency is a normalised Gaussian-weighted average of the input frequencies, so
    non-uniform spacing and array edges are handled (edge kernels simply renormalise)."""
    freqs    = np.asarray(freqs, dtype=float)
    sigma_hz = np.maximum(kernel_A * freqs ** kernel_p, 1e-9) / 3.9199   # 95% full width = 3.92*sigma
    diff     = freqs[:, None] - freqs[None, :]                           # [n_out, n_in] Hz
    W        = np.exp(-0.5 * (diff / sigma_hz[:, None]) ** 2)            # per-output-row sigma
    W       /= W.sum(axis=1, keepdims=True)                             # normalise each output row
    shp = spectrogram.shape
    return (W @ spectrogram.reshape(shp[0], -1)).reshape(shp)


def gaussian_smooth(spectrogram, sigma_time=4, sigma_freq=25,
                    freqs=None, log_frequency_smoothing=False, freq_kernel_A=0.85, freq_kernel_p=0.8):
    """Smooth a [n_freqs, n_times, ...] spectrogram along time and frequency.

    Time is always a constant Gaussian of `sigma_time` bins. Frequency is either a constant
    `sigma_freq` (bins) or, when `log_frequency_smoothing` is True, a frequency-dependent Gaussian
    whose 95% full width is ``freq_kernel_A * f**freq_kernel_p`` Hz (needs `freqs`, the Hz axis).
    """
    out = gaussian_filter1d(spectrogram, sigma=sigma_time, axis=1)      # time (bins)
    if log_frequency_smoothing:
        if freqs is None:
            raise ValueError("log_frequency_smoothing=True requires `freqs` (the [n_freqs] Hz axis)")
        out = variable_freq_gaussian(out, freqs, freq_kernel_A, freq_kernel_p)
    else:
        out = gaussian_filter1d(out, sigma=sigma_freq, axis=0)          # constant frequency (bins)
    return out


def calculate_spectrogram(segments, fs=1024, f_min=1, f_max=200,
                          sigma_time=20, sigma_freq=15,      # 20, 10
                          log_frequency_smoothing=False, freq_kernel_A=0.85, freq_kernel_p=0.8,
                          window_size=256, overlap=0.95, fft_size=5*1024,       # 256, 0-95, 5*1024
                          baseline=None, baseline_segments=None, statistic='z', alpha=0.05):
    """
    Trial spectrograms for a single channel: compute -> crop to [f_min, f_max] Hz -> smooth,
    optionally baseline-normalised per frequency bin.

    Parameters
    ----------3
    segments : ndarray [n_trials, n_samples]  time-domain trials of ONE channel
    f_min, f_max : frequency crop range (Hz)
    sigma_time, sigma_freq : Gaussian smoothing widths (bins)
    baseline : (t0, t1) in seconds relative to segment start, or None.
               Reference window; per frequency bin the mean (mu_f) and std are pooled over
               all baseline timepoints AND all trials of that bin.
    baseline_segments : ndarray [n_trials, n_base_samples], optional. If given, the baseline
               distribution is taken from a SEPARATE set of time-domain trials (same channel,
               same n_trials) instead of an in-segment window; the whole external spectrogram is
               pooled per frequency bin. Overrides `baseline` and enables the statistic.
    statistic : 'z' -> per-trial z-score, returns [n_freqs, n_times, n_trials]
                't' -> two-sample (Welch) t at each (freq, time) point: the across-trial
                       distribution of that bin (n_trials values) vs the pooled baseline
                       distribution of that frequency (n_base_t * n_trials values),
                       returns [n_freqs, n_times]
    alpha : significance threshold for the two-sided p-value (statistic='t' only).

    Returns
    -------
    f   : ndarray [n_freqs]                cropped frequency axis
    t   : ndarray [n_times]                 segment time axis (s)
    Sxx : ndarray  raw power if baseline is None, else z (3D) or t (2D)
    sig : ndarray [n_freqs, n_times] bool   significant bins (statistic='t'), else None
    """
    f, t, Sxx = compute_spectrograms(segments, window_size=window_size,
                                     overlap=overlap, fft_size=fft_size)
    mask = (f >= f_min) & (f <= f_max)          # crop frequency first ...
    f, Sxx = f[mask], Sxx[mask]
    Sxx = gaussian_smooth(Sxx, sigma_time=sigma_time, sigma_freq=sigma_freq, freqs=f,
                          log_frequency_smoothing=log_frequency_smoothing,
                          freq_kernel_A=freq_kernel_A, freq_kernel_p=freq_kernel_p)  # ... then smooth

    external = baseline_segments is not None
    if baseline is None and not external:
        return f, t, Sxx, None

    if external:
        # Baseline distribution from a separate segment (e.g. the encoding pre-onset window),
        # computed on the same frequency grid -> crop -> smooth; all its time columns are pooled.
        _, _, Sxx_b = compute_spectrograms(baseline_segments, window_size=window_size,
                                           overlap=overlap, fft_size=fft_size)
        base = gaussian_smooth(Sxx_b[mask], sigma_time=sigma_time, sigma_freq=sigma_freq, freqs=f,
                               log_frequency_smoothing=log_frequency_smoothing,
                               freq_kernel_A=freq_kernel_A, freq_kernel_p=freq_kernel_p)  # [n_freqs, n_base_t, n_trials]
    else:
        t0, t1 = baseline
        bmask = (t >= t0) & (t < t1)                          # baseline time columns
        base  = Sxx[:, bmask, :]                              # [n_freqs, n_base_t, n_trials]
    mu = base.mean(axis=(1, 2), keepdims=True)                # [n_freqs, 1, 1]  pool time & trials

    if statistic == 't':
        # Two-sample Welch t-test per (freq, time): the across-trial distribution of the
        # bin vs the pooled baseline distribution (all baseline timepoints x all trials)
        # of that frequency. Welch (unequal variance) since the sample sizes differ.
        n_a    = Sxx.shape[2]                                 # n_trials
        mean_a = Sxx.mean(axis=2)                             # [n_freqs, n_times]
        var_a  = Sxx.var(axis=2, ddof=1)                      # [n_freqs, n_times]

        base_flat = base.reshape(base.shape[0], -1)           # [n_freqs, n_base_t * n_trials]
        n_b    = base_flat.shape[1]                           # n_base_t * n_trials
        mean_b = base_flat.mean(axis=1, keepdims=True)        # [n_freqs, 1]
        var_b  = base_flat.var(axis=1, ddof=1, keepdims=True) # [n_freqs, 1]

        sa, sb = var_a / n_a, var_b / n_b                    # squared SEM of each sample
        denom  = np.maximum(np.sqrt(sa + sb), 1e-12)
        t_map  = (mean_a - mean_b) / denom                   # [n_freqs, n_times]  Welch t

        # Welch-Satterthwaite degrees of freedom -> two-sided p -> significance mask
        df  = (sa + sb) ** 2 / (sa ** 2 / (n_a - 1) + sb ** 2 / (n_b - 1))
        p   = 2 * _tdist.sf(np.abs(t_map), df)               # [n_freqs, n_times]
        sig = p < alpha                                      # [n_freqs, n_times] bool
        return f, t, t_map, sig

    # statistic == 'z'
    sd = np.maximum(base.std(axis=(1, 2), keepdims=True), 1e-12)
    return f, t, (Sxx - mu) / sd, None                       # [n_freqs, n_times, n_trials]


_roi_csv_cache = {}


def roi_lookup(participant, elecloc_directory, roi_column='ROI'):
    """electrode_name_1 -> ROI from the original electrode-location CSV (cached per participant).
    roi_column selects which CSV column to read (e.g. 'ROI', 'ROI2', 'ROI3')."""
    key = (participant, elecloc_directory, roi_column)
    if key not in _roi_csv_cache:
        path = os.path.join(elecloc_directory, f'electrode_locations_{participant}.csv')
        with open(path, newline='') as fcsv:
            _roi_csv_cache[key] = {str(r['electrode_name_1']).strip(): r[roi_column]
                                   for r in csv.DictReader(fcsv)}
    return _roi_csv_cache[key]


def roi_int_for(participant, channels, elecloc_directory, roi_column='ROI'):
    """Integer ROI per channel from the CSV (matched by name); -1 for missing / non-numeric."""
    rmap = roi_lookup(participant, elecloc_directory, roi_column)
    return np.array([int(x) if str(x).strip().lstrip('-').isdigit() else -1
                     for x in (rmap.get(str(ch).strip(), 'UNKNOWN ROI') for ch in channels)])


def _smooth_time_gaussian(M, sigma):
    """Gaussian-smooth along time (axis=1) of a [n_units, time] array, NaN-aware.
    Uses normalized convolution so missing samples don't leak in; sigma is in samples."""
    from scipy.ndimage import gaussian_filter1d
    M = np.asarray(M, dtype=np.float32)            # ndimage has no float16 kernel
    finite = np.isfinite(M)
    Mz  = np.where(finite, M, 0.0)
    num = gaussian_filter1d(Mz,                        sigma=sigma, axis=1, mode='nearest')
    den = gaussian_filter1d(finite.astype(np.float32), sigma=sigma, axis=1, mode='nearest')
    with np.errstate(invalid='ignore', divide='ignore'):
        out = num / den
    out[~finite] = np.nan                          # keep originally-missing samples missing
    return out.astype(np.float32)


def nanmean_quiet(a, axis):
    """np.nanmean that stays quiet when a (trial, channel) slice is entirely excluded."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def nanstd_quiet(a, axis, ddof=1):
    """np.nanstd that stays quiet when a slice is entirely excluded (or has too few points)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanstd(a, axis=axis, ddof=ddof)


def stack_time(coll, mode_power, smooth_sigma=None):
    """Per ROI/band list of traces -> stacked [n_units, time] (None if empty), smoothed per unit.

    `coll` is {roi: {band: [trace, ...]}} as collected per phase. In 'trial' mode each entry is
    already [n_trials, time] and the entries are concatenated; otherwise each entry is a single
    [time] trace and they are stacked as rows. `smooth_sigma` (samples) enables Gaussian time
    smoothing of each unit via _smooth_time_gaussian; None disables it."""
    out = {}
    for roi, d in coll.items():
        out[roi] = {}
        for b, v in d.items():
            if not v:
                out[roi][b] = None
                continue
            M = np.concatenate(v, axis=0) if mode_power == 'trial' else np.vstack(v)
            if smooth_sigma:
                M = _smooth_time_gaussian(M, smooth_sigma)
            out[roi][b] = M
    return out


def fig_x(fig, ax, x_data):
    """Data x on `ax` -> figure-fraction x (for labels that span more than one axes)."""
    return fig.transFigure.inverted().transform(ax.transData.transform((x_data, 0)))[0]


def load_pdf_icon(pdf_path, dpi=600):
    """First PDF page -> full-resolution RGBA array (transparent bg) via anti-aliased Ghostscript, cached."""
    png_path = f"{os.path.splitext(pdf_path)[0]}_r{dpi}.png"
    if not os.path.exists(png_path) or os.path.getmtime(png_path) < os.path.getmtime(pdf_path):
        gs = shutil.which('gs') or '/usr/local/bin/gs'
        subprocess.run([gs, '-q', '-dSAFER', '-dBATCH', '-dNOPAUSE',
                        '-dTextAlphaBits=4', '-dGraphicsAlphaBits=4',   # 4x supersampled edges
                        '-sDEVICE=pngalpha', f'-r{dpi}', f'-sOutputFile={png_path}', pdf_path], check=True)
    return plt.imread(png_path)


def _bin_average(arr, axis, n_out):
    """Average `arr` along `axis` into `n_out` (roughly) equal index-bins. No-op if
    n_out is None or already >= the current size along that axis."""
    n_in = arr.shape[axis]
    if n_out is None or n_out <= 0 or n_out >= n_in:
        return arr
    edges = np.linspace(0, n_in, n_out + 1).astype(int)       # bin boundaries (indices)
    parts = [arr.take(range(edges[i], edges[i + 1]), axis=axis).mean(axis=axis, keepdims=True)
             for i in range(n_out)]
    return np.concatenate(parts, axis=axis)


def downsample_spectrogram(f, t, Sxx, freq_per_hz=1, n_per_s=None):
    """
    Downsample a spectrogram by averaging within bins (anti-aliasing, lossy but clean).

    Frequency (axis 0) is reduced to ~`freq_per_hz` bins per Hz; time (axis 1) is reduced
    to ~`n_per_s` bins per second (None keeps it). Any trailing axes (e.g. trials) are
    preserved.

    Parameters
    ----------
    f, t        : frequency [n_freqs] and time [n_times] axes
    Sxx         : ndarray, freq on axis 0 and time on axis 1
                  ([n_freqs, n_times] or [n_freqs, n_times, n_trials], etc.)
    freq_per_hz : target frequency resolution in bins per Hz (1 -> ~1 bin/Hz)
    n_per_s     : target time resolution in bins per second (None = leave time untouched)

    Returns
    -------
    f_ds, t_ds, Sxx_ds : downsampled axes and array (axes averaged the same way)
    """
    n_freq_out = max(1, int(round((f[-1] - f[0]) * freq_per_hz)))
    n_time_out = max(1, int(round((t[-1] - t[0]) * n_per_s))) if n_per_s else None
    Sxx_ds = _bin_average(Sxx, axis=0, n_out=n_freq_out)
    Sxx_ds = _bin_average(Sxx_ds, axis=1, n_out=n_time_out)
    f_ds = _bin_average(np.asarray(f, float), axis=0, n_out=n_freq_out)
    t_ds = _bin_average(np.asarray(t, float), axis=0, n_out=n_time_out)
    return f_ds, t_ds, Sxx_ds


def save_all_channel_spectrograms(eeg, idx_start, idx_end, keep_masks, pre_s, post_s,
                                  chanNames, chanLocations, chanROI, participant, save_dir,
                                  fs=1024, f_min=1, f_max=200, tag='encoding',
                                  baseline_s=None, baseline_start=None,
                                  downsample=True, ds_freq_per_hz=1, ds_n_per_s=50,
                                  exclude_trials=True, trial_end=None, window_size=256,
                                  log_frequency_smoothing=False, freq_kernel_A=0.85, freq_kernel_p=0.8):
    """Per-trial z-scored spectrograms for ALL channels -> one npz (+ a trial-averaged npz).

    Segments span [idx_start - pre_s, idx_end + post_s] and the time axis is shifted so 0 = idx_start
    (encoding onset / last click). The z-score baseline is either:
      * in-segment    : the first `baseline_s` seconds (default `pre_s`) of each segment, or
      * external      : if `baseline_start` [n_trials] is given, a separate `baseline_s`-second
                        window starting at that sample per trial (e.g. the encoding pre-onset window).

    scipy centres every STFT column in its `window_size`-sample window, so no column centre exists in
    the outer half-window of a segment. Each segment is therefore cut with half a window of extra data
    at both ends and the spectrogram is cropped back afterwards; the returned axis covers the FULL
    [-pre_s, +post_s] and the baseline covers the full `baseline_s` seconds. Note this means the
    outermost columns legitimately draw on data from just outside the requested window.
    `tag` ('encoding'/'retrieval') selects the output subfolder. keep_masks is [n_trials, n_channels];
    when `exclude_trials`, each electrode's flagged trials are NaN-masked. `trial_end` [n_trials],
    if given, is the sample at which each trial ends (last click): time bins beyond it are NaN-masked
    so post-trial data of short trials never enters the trial average. Returns
    (per_trial_dict, trial_average_dict)."""
    baseline_s = pre_s if baseline_s is None else baseline_s
    external   = baseline_start is not None
    n_channels = eeg.shape[1]
    n_trials   = len(idx_start)
    pad_s      = window_size / (2.0 * fs)     # half a window: the outer strip with no column centre
    f_all = t_all = None
    sxx_all = []
    n_excluded = 0
    for ci in range(n_channels):
        trials_ci = np.array([eeg[int(s - fs * (pre_s + pad_s)):int(e + fs * (post_s + pad_s)), ci]
                              for s, e in zip(idx_start, idx_end)])            # [n_trials, n_samples]  padded
        if external:
            # pad the external baseline window too, so its columns span the full baseline_s
            base_ci = np.array([eeg[int(b - fs * pad_s):int(b + fs * (baseline_s + pad_s)), ci]
                                for b in baseline_start])
            f_all, t_all, Sxx_ci, _ = calculate_spectrogram(trials_ci, fs=fs, f_min=f_min, f_max=f_max,
                                                            window_size=window_size,
                                                            log_frequency_smoothing=log_frequency_smoothing,
                                                            freq_kernel_A=freq_kernel_A, freq_kernel_p=freq_kernel_p,
                                                            baseline_segments=base_ci, statistic='z')
        else:
            f_all, t_all, Sxx_ci, _ = calculate_spectrogram(trials_ci, fs=fs, f_min=f_min, f_max=f_max,
                                                            window_size=window_size,
                                                            log_frequency_smoothing=log_frequency_smoothing,
                                                            freq_kernel_A=freq_kernel_A, freq_kernel_p=freq_kernel_p,
                                                            baseline=(pad_s, pad_s + baseline_s), statistic='z')
        # crop the padding back off: keep the columns covering the requested [-pre_s, +post_s]
        seg_s  = trials_ci.shape[1] / fs
        keep_t = (t_all >= pad_s - 1e-9) & (t_all <= seg_s - pad_s + 1e-9)
        t_all, Sxx_ci = t_all[keep_t], Sxx_ci[:, keep_t, :]
        if downsample:
            f_all, t_all, Sxx_ci = downsample_spectrogram(f_all, t_all, Sxx_ci,
                                                          freq_per_hz=ds_freq_per_hz, n_per_s=ds_n_per_s)
        if exclude_trials:
            bad = ~keep_masks[:, ci]                                          # trials flagged for THIS electrode only
            Sxx_ci[:, :, bad] = np.nan                                        # NaN-mask them (kept for the other electrodes)
            n_excluded += int(bad.sum())
        sxx_all.append(Sxx_ci.astype(np.float32))                            # [n_freqs, n_times, n_trials]
    t_all = t_all - (pre_s + pad_s)                                           # shift so 0 = idx_start
    sxx_all = np.array(sxx_all)                                              # [n_channels, n_freqs, n_times, n_trials]
    if trial_end is not None:
        end_rel  = (np.asarray(trial_end) - np.asarray(idx_start)) / fs       # [n_trials] trial end, s after idx_start
        past_end = t_all[:, None] > end_rel[None, :]                          # [n_times, n_trials]
        sxx_all[:, :, past_end] = np.nan                                      # drop post-trial bins of short trials
        print(f"  [{tag}] Trial-end masking: {past_end.mean():.1%} of time-trial bins after the last click")
    #if exclude_trials:
    #    print(f"  [{tag}] Spectrogram trial exclusion: {n_excluded}/{n_trials * n_channels} "
    #           f"trial-electrode pairs NaN-masked")

    per_trial = {'channels': chanNames, 'location': chanLocations, 'roi': chanROI,
                 'freqs': f_all, 'times': t_all, 'sxx': sxx_all}
    subdir = 'spectrograms' if tag == 'encoding' else f'spectrograms_{tag}'
    spectro_dir = os.path.join(save_dir, subdir)
    os.makedirs(spectro_dir, exist_ok=True)
    spectro_path = os.path.join(spectro_dir, f'{participant}_spectrograms.npz')
    np.savez_compressed(spectro_path, **per_trial)                           # lossless zlib compression
    print(f"  [{tag}] Saved all-channel spectrograms {sxx_all.shape}")

    sxx_avg = np.nanmean(sxx_all, axis=-1)                                   # [n_channels, n_freqs, n_times]  nanmean ignores masked trials
    trial_average = {'channels': chanNames, 'location': chanLocations, 'roi': chanROI,
                     'freqs': f_all, 'times': t_all, 'sxx': sxx_avg}
    spectro_avg_dir = os.path.join(spectro_dir, 'trial_average')
    os.makedirs(spectro_avg_dir, exist_ok=True)
    spectro_avg_path = os.path.join(spectro_avg_dir, f'{participant}_spectrograms.npz')
    np.savez_compressed(spectro_avg_path, **trial_average)
    # print(f"  [{tag}] Saved trial-averaged spectrograms {sxx_avg.shape} -> {spectro_avg_path}")
    return per_trial, trial_average


def reveal_path_turns(path):
    """Number of turns (direction changes) along a reveal path.

    `path` is a [n, 2] array of (row, col) cells.  Consecutive cells are unit steps, so a turn is
    where the step direction (sign of drow, dcol) changes from the previous step.
    """
    path = np.asarray(path)
    dirs = [(np.sign(b[0] - a[0]), np.sign(b[1] - a[1])) for a, b in zip(path, path[1:])]
    return int(sum(d != p for d, p in zip(dirs[1:], dirs[:-1])))


def trial_is_hard(path):
    """Difficulty of a single trial from its reveal path (a [7, 2] array of (row, col) cells).

    Easy (returns 0):
      * a 2-turn path, or
      * a 5-turn 'easy' layout: a diagonal ladder from one corner to the opposite corner, or a
        tight serpentine only 2 tiles wide.
    Hard (returns 1): everything else (3-turn, 4-turn, and irregular 3-wide 5-turn paths).
    """
    path = np.asarray(path)
    n_turns = reveal_path_turns(path)
    if n_turns == 2:
        return 0
    if n_turns == 5:
        rspan = path[:, 0].max() - path[:, 0].min()
        cspan = path[:, 1].max() - path[:, 1].min()
        ends  = {tuple(path[0]), tuple(path[-1])}
        diagonal = ends in ({(3, 0), (0, 3)}, {(0, 0), (3, 3)})   # corner -> opposite corner
        two_wide = min(rspan, cspan) == 1                         # path only 2 tiles wide
        return 0 if (diagonal or two_wide) else 1
    return 1


def trial_statistics(marker, marker_idx, fs=1024, encoding_seconds=3.5):
    """Segment a game's markers into completed trials and return per-trial behaviour + epochs.

    A round is a group of 7 'Reveal_row{r}_col{c}' markers followed by up to 7 'Click...' markers;
    a wrong 'ClickIncorrect' ends the round early.  Rounds are split on reveal groups (robust to
    'Reset_board' / 'End_testphase' / 'Start_game' between rounds, from stitched experiments).
    Only *completed* rounds are kept: those that ended with their final correct click (all 7 correct)
    or with a false click; broken rounds without a final click are dropped.  All returned arrays are
    aligned and ordered by trial ([n_trials] or [n_trials, 7]).

    Parameters
    ----------
    marker           : sequence of marker strings (allmarker['marker']).
    marker_idx       : the matching EEG sample indices (allmarker['index']).
    fs               : sampling rate (Hz), for the encoding-window length.
    encoding_seconds : encoding window duration after the first reveal (s).

    Returns
    -------
    dict with:
      success            : int   [n_trials]      1 if the trial ended with all 7 correct clicks else 0.
      difficulty         : int   [n_trials]      0 = easy, 1 = hard (see `trial_is_hard`).
      reveal_trials      : int   [n_trials, 7]   marker-list indices of each trial's 7 reveals.
      reveal_paths       : int   [n_trials, 7, 2] (row, col) coordinates of each trial's reveal path.
      reveal_turns       : int   [n_trials]      number of turns in each trial's reveal path.
      idx_start_encoding : int   [n_trials]      EEG sample of the first reveal (encoding onset).
      idx_end_encoding   : int   [n_trials]      idx_start_encoding + fs * encoding_seconds.
      first_click        : int   [n_trials]      EEG sample of the trial's first click (retrieval).
      last_click         : int   [n_trials]      EEG sample of the trial's last click (retrieval).
      click_trials       : float [n_trials, 7]   EEG sample of every click, NaN-padded after the last.
    """
    marker = list(marker)
    marker_idx = np.asarray(marker_idx)
    is_reveal = lambda m: isinstance(m, str) and m.startswith('Reveal_')
    is_click  = lambda m: isinstance(m, str) and m.startswith('Click')

    reveals_all = [i for i, m in enumerate(marker) if is_reveal(m)]
    bounds = [i for i in reveals_all if i == 0 or not is_reveal(marker[i - 1])] + [len(marker)]
    rounds = [([k for k in range(lo, hi) if is_reveal(marker[k])],    # (reveal idx, click idx) per round
               [k for k in range(lo, hi) if is_click(marker[k])])
              for lo, hi in zip(bounds[:-1], bounds[1:])]

    def completed(rev, clk):                          # ended by the final correct click or a false click
        return bool(clk) and (marker[clk[-1]].startswith('ClickIncorrect')
                              or sum(marker[k].startswith('ClickCorrect') for k in clk) == len(rev))
    rounds = [(rev, clk) for rev, clk in rounds if completed(rev, clk)]

    reveal_trials = np.array([rev for rev, _ in rounds])                          # [n_trials, 7]
    success = np.array([marker[clk[-1]].startswith('ClickCorrect') for _, clk in rounds], dtype=int)
    reveal_paths = np.array([[list(map(int, re.match(r'Reveal_row(\d+)_col(\d+)', marker[k]).groups()))
                              for k in rev] for rev, _ in rounds])                # [n_trials, 7, 2]
    reveal_turns = np.array([reveal_path_turns(path) for path in reveal_paths])   # [n_trials]
    difficulty   = np.array([trial_is_hard(path) for path in reveal_paths], dtype=int)

    # Encoding window: from the first reveal of each trial for `encoding_seconds`.
    idx_start_encoding = marker_idx[reveal_trials[:, 0]]
    idx_end_encoding   = idx_start_encoding + int(round(fs * encoding_seconds))
    # Retrieval clicks: EEG sample of every click, NaN-padded after the last (failed trials click < 7).
    click_trials = np.full((len(rounds), 7), np.nan)
    for t, (_, clk) in enumerate(rounds):
        click_trials[t, :len(clk)] = marker_idx[clk]
    first_click = marker_idx[[clk[0]  for _, clk in rounds]]
    last_click  = marker_idx[[clk[-1] for _, clk in rounds]]

    return {'success': success, 'difficulty': difficulty, 'reveal_trials': reveal_trials,
            'reveal_paths': reveal_paths, 'reveal_turns': reveal_turns,
            'idx_start_encoding': idx_start_encoding, 'idx_end_encoding': idx_end_encoding,
            'first_click': first_click, 'last_click': last_click, 'click_trials': click_trials}


def success_by_load(stats_all):
    """Success rate under low vs high cognitive load, per participant, with a CMH test.

    Load is the trial difficulty from `trial_is_hard` (0 = low, 1 = high).  Rates are computed
    *within* each participant and then averaged, so participants count equally regardless of how
    many trials they completed.

    The low-vs-high comparison is a Cochran-Mantel-Haenszel test: each participant contributes one
    2x2 table (load x outcome) and the strata are combined on the odds-ratio scale.  This suits the
    nested design - a trial outcome is binomial (correct / incorrect) and trials are nested in
    participants - and it needs no equal number of trials per participant or per condition, since
    each stratum is weighted by its own margins instead of pooling trials across participants.

    Parameters
    ----------
    stats_all : dict {participant: `trial_statistics` output}.

    Returns
    -------
    dict with:
      participants : [n_participants]        keys of `stats_all`, in order.
      rate         : [n_participants, 2]     per-participant success rate, columns (low, high);
                                             NaN if that participant has no trial of that load.
      n_trials     : [n_participants, 2]     completed trials per participant, columns (low, high).
      mean, sem    : [2]                     across-participant mean and SEM of `rate`.
      tables       : [2, 2, n_participants]  CMH strata (rows low/high load, cols correct/incorrect).
      statistic    : float                   CMH chi2 (1 df, continuity-corrected).
      pvalue       : float                   its p-value.
      odds_ratio   : float                   Mantel-Haenszel pooled odds ratio (low vs high).
    """
    participants = list(stats_all)
    tables = np.zeros((2, 2, len(participants)), dtype=int)     # [load, outcome, participant]
    n_trials = np.zeros((len(participants), 2), dtype=int)
    rate = np.full((len(participants), 2), np.nan)
    for i, p in enumerate(participants):
        st = stats_all[p]
        for load in (0, 1):
            sel = st['difficulty'] == load
            tables[load, 0, i] = np.sum(sel & (st['success'] == 1))     # correct
            tables[load, 1, i] = np.sum(sel & (st['success'] == 0))     # incorrect
            n_trials[i, load]  = sel.sum()
            if sel.any():
                rate[i, load] = st['success'][sel].mean()

    # Participants missing a load level carry no information and would be an all-zero stratum.
    keep = (tables.sum(axis=1) > 0).all(axis=0)
    cmh = StratifiedTable(tables[:, :, keep].astype(float))
    test = cmh.test_null_odds(correction=True)

    n_valid = np.sum(~np.isnan(rate), axis=0)
    return {'participants': participants, 'rate': rate, 'n_trials': n_trials,
            'mean': np.nanmean(rate, axis=0),
            'sem': np.nanstd(rate, axis=0, ddof=1) / np.sqrt(n_valid),
            'tables': tables, 'statistic': test.statistic, 'pvalue': test.pvalue,
            'odds_ratio': cmh.oddsratio_pooled}


def click_hazard(stats_all, select=None):
    """Likelihood of failing on each of the 7 clicks, pooled over trials and participants.

    hazard(k) = P(the k-th click is wrong | the trial reached click k).

    Parameters
    ----------
    stats_all : dict {participant: `trial_statistics` output}.
    select    : callable(difficulty array) -> bool mask picking the trials to include
                (e.g. `lambda d: d == 1` for high load).  None keeps every trial.

    Returns
    -------
    hazard : [7] per-click failure likelihood (%).
    se     : [7] binomial standard error of `hazard` (%).
    n      : int number of trials entering click 1.
    """
    reached = np.zeros(7)
    failed  = np.zeros(7)
    for st in stats_all.values():
        sel = np.ones_like(st['difficulty'], dtype=bool) if select is None else select(st['difficulty'])
        n_clicks = (~np.isnan(st['click_trials'])).sum(axis=1)      # clicks made per trial
        for k in range(1, 8):
            reached[k - 1] += np.sum(sel & (n_clicks >= k))                         # reached click k
            failed[k - 1]  += np.sum(sel & (st['success'] == 0) & (n_clicks == k))  # failed at click k
    p = failed / reached
    return 100 * p, 100 * np.sqrt(p * (1 - p) / reached), int(reached[0])


def load_mixed_model(trials_by_load, log=True):
    """Linear mixed model for a continuous trial measure: y ~ high + (1 + high | participant).

    Trials stay nested in participants: every trial enters, and the load effect may differ between
    participants (random slope), so the test is against that between-participant variability.

    Parameters
    ----------
    trials_by_load : {'low': {pid: 1-D array}, 'high': {pid: 1-D array}} per-trial values.
    log            : fit on log(y), so the effect is a ratio (high / low).

    Returns
    -------
    dict with:
      beta, se, pvalue : fixed effect of high load (log scale if `log`), its SE and Wald p-value.
      ratio            : exp(beta), high / low (only meaningful if `log`).
      n_trials, n_participants, converged.
    """
    rows = [(p, int(c == 'high'), v) for c in ('low', 'high')
            for p, vals in trials_by_load[c].items() for v in vals]
    df = pd.DataFrame(rows, columns=['pid', 'high', 'y'])
    if log:
        df['y'] = np.log(df['y'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = smf.mixedlm('y ~ high', df, groups='pid', re_formula='1 + high').fit(reml=True)
    b = m.params['high']
    return {'beta': b, 'se': m.bse['high'], 'pvalue': m.pvalues['high'], 'ratio': np.exp(b),
            'n_trials': len(df), 'n_participants': df['pid'].nunique(), 'converged': m.converged}


def success_mixed_model(stats_all, n_agq=9):
    """Logistic mixed model: success ~ high + (1 + high | participant), fit by maximum likelihood.

    The binary counterpart of `load_mixed_model`.  The random intercept and slope (correlated,
    bivariate normal) are integrated out per participant with adaptive Gauss-Hermite quadrature
    (`n_agq` nodes per dimension), as in lme4's glmer(nAGQ > 1).  The p-value is a Wald z test on the
    load coefficient, with its SE from the numerical Hessian of the marginal log-likelihood.

    Parameters
    ----------
    stats_all : dict {participant: `trial_statistics` output}.
    n_agq     : quadrature nodes per random-effect dimension.

    Returns
    -------
    dict with:
      beta, se, pvalue : fixed effect of high load (log-odds), its SE and Wald p-value.
      odds_ratio       : exp(beta), odds of success high / low.
      sd_intercept, sd_slope, corr : random-effect SDs (log-odds) and their correlation.
      n_trials, n_participants, converged.
    """
    from scipy.optimize import minimize
    from scipy.special import expit, log_expit
    from scipy.stats import norm

    groups = [(np.column_stack([np.ones(len(st['success'])), st['difficulty']]).astype(float),
               st['success'].astype(float)) for st in stats_all.values()]
    gh_z, gh_w = np.polynomial.hermite.hermgauss(n_agq)
    Z = np.array(np.meshgrid(gh_z, gh_z)).reshape(2, -1).T                  # [n_agq**2, 2]
    logW = np.log(np.outer(gh_w, gh_w).ravel()) + np.sum(Z ** 2, axis=1)

    def unpack(th):
        s0, s1, r = np.exp(th[2]), np.exp(th[3]), np.tanh(th[4])
        return th[:2], np.array([[s0 ** 2, r * s0 * s1], [r * s0 * s1, s1 ** 2]])

    def negloglik(th):
        beta, S = unpack(th)
        Si = np.linalg.inv(S)
        logdet = np.linalg.slogdet(S)[1]
        total = 0.0
        for X, y in groups:
            eta0 = X @ beta
            def h(b):                                                       # log p(y | b) + log N(b; 0, S)
                eta = eta0[:, None] + X @ b.T if b.ndim == 2 else eta0 + X @ b
                ll = (y[:, None] if b.ndim == 2 else y) * eta + log_expit(-eta)
                q = np.einsum('...i,ij,...j->...', b, Si, b)
                return ll.sum(axis=0) - 0.5 * q - 0.5 * logdet - np.log(2 * np.pi)
            b = np.zeros(2)
            for _ in range(50):                                             # Newton for the mode of h
                mu = expit(eta0 + X @ b)
                g = X.T @ (y - mu) - Si @ b
                H = (X * (mu * (1 - mu))[:, None]).T @ X + Si
                step = np.linalg.solve(H, g)
                b = b + step
                if np.max(np.abs(step)) < 1e-10:
                    break
            mu = expit(eta0 + X @ b)
            H = (X * (mu * (1 - mu))[:, None]).T @ X + Si
            L = np.linalg.cholesky(np.linalg.inv(H))
            nodes = b + np.sqrt(2) * Z @ L.T
            v = h(nodes) + logW
            vmax = v.max()
            total += vmax + np.log(np.exp(v - vmax).sum()) + np.log(2) + np.log(np.linalg.det(L))
        return -total

    th0 = np.array([0.0, 0.0, np.log(0.5), np.log(0.5), 0.0])
    res = minimize(negloglik, th0, method='Nelder-Mead',
                   options={'xatol': 1e-7, 'fatol': 1e-9, 'maxiter': 20000, 'maxfev': 20000})
    res = minimize(negloglik, res.x, method='BFGS')

    eps = 1e-4                                                              # numerical Hessian (central differences)
    k = len(res.x)
    Hs = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.eye(k)[i] * eps, np.eye(k)[j] * eps
            Hs[i, j] = Hs[j, i] = (negloglik(res.x + ei + ej) - negloglik(res.x + ei - ej)
                                   - negloglik(res.x - ei + ej) + negloglik(res.x - ei - ej)) / (4 * eps ** 2)
    se = np.sqrt(np.diag(np.linalg.inv(Hs)))
    b, s = res.x[1], se[1]
    return {'beta': b, 'se': s, 'pvalue': 2 * norm.sf(abs(b / s)), 'odds_ratio': np.exp(b),
            'sd_intercept': np.exp(res.x[2]), 'sd_slope': np.exp(res.x[3]), 'corr': np.tanh(res.x[4]),
            'n_trials': int(sum(len(y) for _, y in groups)), 'n_participants': len(groups),
            'converged': bool(res.success)}


def load_roi_spectrograms(root, label, roi, trial_mask, elecloc_directory, participants):
    """Pool the per-trial spectrograms under `root` for one ROI: one map per trial (electrode average),
    successful clean trials only (trial_mask {(pid, ch): [n_trials] bool}); electrodes without such a
    trial are skipped. Returns (S [n_freqs, n_times, n_trials], freqs, times)."""
    units, n_total, n_sel, pids, ntr = [], 0, 0, set(), []
    freqs = times = None
    print(f"{label}")
    for path in sorted(glob.glob(os.path.join(root, '*_spectrograms.npz'))):
        participant = os.path.basename(path).split('_')[0]
        if participant not in participants:
            continue
        d = np.load(path, allow_pickle=True)
        sxx, chans = d['sxx'], d['channels']              # [n_ch, nf, nt, ntr]
        if freqs is None:
            freqs, times = d['freqs'].copy(), d['times'].copy()
            print(f"  recorded window: {times[0]:.2f} to {times[-1]:.2f} s ({len(times)} bins)")
        if sxx.shape[2] != len(times):
            raise ValueError(f"{participant}: {sxx.shape[2]} time bins, expected {len(times)} — this "
                             f"{label} file was written with a different window and cannot be pooled")
        sxx = np.array(sxx, copy=True)                    # own copy: the trial masking writes into it
        keep_elec = np.array([bool(trial_mask.get((participant, str(ch).strip()), np.zeros(1, bool)).any()) for ch in chans])
        n_trials_elec = np.zeros(len(chans), dtype=int)
        for ci, ch in enumerate(chans):                   # the other trials are NaN'd, like the artifact trials already are
            if keep_elec[ci]:
                m = trial_mask[(participant, str(ch).strip())]
                if len(m) != sxx.shape[-1]:
                    raise ValueError(f"{participant} {ch}: {len(m)} trials in the selector vs "
                                     f"{sxx.shape[-1]} in the {label} spectrogram file")
                sxx[ci][:, :, ~m] = np.nan
                n_trials_elec[ci] = int(m.sum())
        roi_mask = roi_int_for(participant, chans, elecloc_directory) == roi
        n_total += int(roi_mask.sum())
        sel = roi_mask & keep_elec
        n_sel += int(sel.sum())
        if sel.any():
            pids.add(participant)
            ntr.extend(n_trials_elec[sel].tolist())
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                u = np.nanmean(sxx[sel], axis=0).astype(np.float32)   # [nf, nt, n_trials_p]
            units.append(u[:, :, np.isfinite(u).any(axis=(0, 1))])   # drop the trials no selected electrode contributed
        del d, sxx, keep_elec
        gc.collect()
        print(f"  loaded {participant}")
    S = np.concatenate(units, axis=-1) if units else None
    print(f"\n{label} — trials: success\n  roi {roi}: {n_sel:4d}/{n_total:4d} elecs, {len(pids)} pt  ->  "
          f"{0 if S is None else S.shape[-1]} trials" + (f", {np.median(ntr):.0f} trials/elec (median)" if ntr else ''))
    return S, freqs, times


def _tmap_from_sums(sums, n, ss):
    """One-sample t vs 0 from per-pixel sum / count / sum of squares (sign flips leave n and ss)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        m = sums / n
        return m / np.sqrt((ss - n * m ** 2) / (n - 1) / n)


def spectro_sig_map(Sxx, alpha=0.05):
    """One-sample t vs 0 per pixel across the units of Sxx [n_freqs, n_times, n_units], significance after
    Benjamini-Yekutieli FDR over the panel's pixels. Returns (t_map, sig), each [n_freqs, n_times]."""
    from statsmodels.stats.multitest import multipletests
    X = np.moveaxis(Sxx, -1, 0).astype(float)
    fin = np.isfinite(X)
    X0, n = np.where(fin, X, 0.0), fin.sum(0)
    t = _tmap_from_sums(X0.sum(0), n, (X0 ** 2).sum(0))
    with np.errstate(invalid='ignore'):
        p = 2 * _tdist.sf(np.abs(t), np.where(n > 1, n - 1, np.nan))
    sig, ok = np.zeros(p.shape, bool), np.isfinite(p)
    if ok.any():
        sig[ok] = multipletests(p[ok], alpha=alpha, method='fdr_by')[0]
    return t, sig


def kde_vals(samples, coord_vals, bw=0.25):
    """Compute a Gaussian KDE along coord_vals, scaled by sample count."""
    samples = np.asarray(samples)
    if samples.size < 2 or np.allclose(samples, samples[0]):
        return np.zeros_like(coord_vals)
    kde = gaussian_kde(samples, bw_method=bw)
    return kde(coord_vals) * len(samples)


def _lmm_frame(subs, labels=None):
    """Stack `select()`-style sub-tables into one long frame for `smf.mixedlm`.

    Each sub-table is a dict of aligned per-observation arrays with at least 'power',
    'participant', 'channel' and 'trial'; one row = one trial on one electrode.  Electrode and
    trial ids are prefixed with the participant, since channel names and trial numbers restart
    within each participant and would otherwise be pooled across them.
    """
    parts = []
    for sub, lab in zip(subs, labels if labels is not None else [None] * len(subs)):
        pid = np.asarray(sub['participant'], dtype=str)
        f = pd.DataFrame({'power'      : np.asarray(sub['power'], dtype=float),
                          'participant': pid,
                          'electrode'  : np.char.add(np.char.add(pid, '/'),
                                                     np.asarray(sub['channel'], dtype=str)),
                          'trial'      : np.char.add(np.char.add(pid, '/'),
                                                     np.asarray(sub['trial'], dtype=str))})
        if lab is not None:
            f['cond'] = lab
        parts.append(f)
    df = pd.concat(parts, ignore_index=True)
    return df[np.isfinite(df['power'])].reset_index(drop=True)


def _lmm_fit(df, formula, term, random=('participant', 'electrode', 'trial'), reml=True):
    """Fit `formula` with a random intercept per level in `random`, and report `term`.

    The random intercepts absorb the level differences between participants, between electrodes
    and between trials; what is left for the fixed effect is the within-unit contrast.  Unequal
    electrode and trial counts are then a matter of how precisely each unit is estimated, not of
    how much weight it carries.

    `random` selects which levels to include, in any combination:
      * with 'participant', it is the grouping factor and the others are variance components
        inside it - electrodes nested in participants, trials crossed with electrodes.
      * without it, the model has a single group and the remaining levels are plain crossed
        random intercepts.  Electrode ids are participant-prefixed, so an electrode intercept
        still absorbs its participant's offset; what is lost is treating participants as a
        sample from a population (fine for a within-electrode contrast, where the participant
        level contributes almost nothing, but it makes a between-unit test anti-conservative).
    """
    levels = [lv for lv in ('participant', 'electrode', 'trial') if lv in random]
    by_participant = 'participant' in levels
    vc = {lv: f'0 + C({lv})' for lv in levels if lv != 'participant'}
    if by_participant:
        groups, re_formula = df['participant'], '1'
    else:
        groups, re_formula = pd.Series('all', index=df.index), '0'   # one group -> crossed intercepts only
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                 # boundary / convergence chatter on ~0 variances
        res = smf.mixedlm(formula, df, groups=groups, re_formula=re_formula,
                          vc_formula=vc or None).fit(reml=reml, method='lbfgs')
    var = dict(zip(res.model.exog_vc.names, np.asarray(res.vcomp, dtype=float)))   # name -> variance
    return {'test': 'lmm', 'estimate': float(res.params[term]), 'se': float(res.bse[term]),
            'z': float(res.tvalues[term]), 'statistic': float(res.tvalues[term]),
            'pvalue': float(res.pvalues[term]),
            'n_obs': int(len(df)), 'n_participants': int(df['participant'].nunique()),
            'n_electrodes': int(df['electrode'].nunique()), 'n_trials': int(df['trial'].nunique()),
            'random': tuple(levels),
            'var_participant': float(np.asarray(res.cov_re)[0, 0]) if by_participant else np.nan,
            'var_electrode': var.get('electrode', np.nan), 'var_trial': var.get('trial', np.nan),
            'var_residual': float(res.scale), 'converged': bool(res.converged), 'result': res}


def lmm_condition_test(sub_a, sub_b, labels=('a', 'b'), random=('electrode', 'trial'), reml=True):
    """Test two conditions against each other at the trial level with a linear mixed-effects model.

        power ~ condition + (1 | electrode) + (1 | trial)          # `random`, the default
        power ~ condition + (1 | participant) + (1 | electrode) + (1 | trial)

    Power is continuous, so a linear model is the right family; the random intercepts handle the
    nesting that a t-test on per-electrode means cannot.  Averaging trials per electrode and then
    running a paired t-test gives every electrode the same weight no matter how many trials sit
    behind its mean, and treats the electrodes of one participant as independent observations -
    both inflate the effective n.  Here `condition` is a within-electrode, within-trial contrast,
    and its standard error is estimated with those variances separated out.

    Parameters
    ----------
    sub_a, sub_b : `select()`-style sub-tables, one per condition (see `_lmm_frame`).
    labels       : names of the two conditions; the estimate is `labels[0]` - `labels[1]`.
    random       : levels to give a random intercept (see `_lmm_fit`).  The default drops the
                   participant level: electrode ids are participant-prefixed, so the electrode
                   intercepts still absorb each participant's offset, and the contrast is within
                   electrode, which leaves the participant variance almost nothing to do.  Add
                   'participant' back for the fuller three-level model.
    reml         : REML (default) or ML fitting.

    Returns
    -------
    dict with estimate (a - b), se, z, pvalue, the n's, the variance components, converged, and
    the fitted statsmodels `result`.
    """
    a, b = labels
    df = _lmm_frame([sub_a, sub_b], labels=[a, b])
    df['cond'] = pd.Categorical(df['cond'], categories=[b, a])      # b = reference -> estimate is a - b
    return _lmm_fit(df, 'power ~ cond', f'cond[T.{a}]', random=random, reml=reml)


def lmm_vs_zero(sub, random=('participant', 'electrode', 'trial'), reml=True):
    """Test one condition's power against 0 (its own baseline) with the same mixed-effects model.

        power ~ 1 + (1 | participant) + (1 | electrode) + (1 | trial)

    The intercept is the condition's mean power once the participant, electrode and trial levels
    are accounted for; its Wald test is the vs-baseline test.  Same rationale as
    `lmm_condition_test` - see there.  Returns the same dict, with estimate = that mean.

    Unlike the condition contrast this is a between-unit quantity - a mean, not a within-electrode
    difference - so the participant level does carry weight here and stays in `random` by default.
    """
    return _lmm_fit(_lmm_frame([sub]), 'power ~ 1', 'Intercept', random=random, reml=reml)


def _summary(estimate, se, statistic, pvalue, df, test, **extra):
    """Common result dict, so the callers can treat every test the same."""
    out = {'test': test, 'estimate': float(estimate), 'se': float(se),
           'statistic': float(statistic), 'pvalue': float(pvalue),
           'n_obs': int(len(df)), 'n_participants': int(df['participant'].nunique()),
           'n_electrodes': int(df['electrode'].nunique()), 'n_trials': int(df['trial'].nunique()),
           'converged': True}
    out.update(extra)
    return out


def _n_usable(sub):
    """Rows of a select()-style sub-table that carry a usable power value."""
    return int(np.isfinite(np.asarray(sub['power'], dtype=float)).sum())


def _empty_result(test, note, subs=()):
    """Result dict for a test that cannot run (empty subgroup, too few trials): NaN, not a crash.

    Same keys as `_summary` / `_lmm_fit`, so the callers can format it like any other result;
    `converged` is False and `note` says why nothing was fitted.
    """
    units, trials = set(), set()
    for sub in subs:
        pid = np.asarray(sub['participant'], dtype=str)
        units.update(np.char.add(np.char.add(pid, '/'), np.asarray(sub['channel'], dtype=str)))
        trials.update(np.char.add(np.char.add(pid, '/'), np.asarray(sub['trial'], dtype=str)))
    return {'test': test, 'estimate': np.nan, 'se': np.nan, 'statistic': np.nan, 'z': np.nan,
            'pvalue': np.nan, 'n_obs': sum(_n_usable(s) for s in subs),
            'n_participants': len({u.split('/')[0] for u in units}),
            'n_electrodes': len(units), 'n_trials': len(trials),
            'converged': False, 'note': note}


def condition_test(sub_a, sub_b, labels=('a', 'b')):
    """Two conditions against each other: mixed model with random intercepts for participant and electrode
    (`lmm_condition_test`). Returns test, estimate, se, statistic, pvalue, the n's, converged."""
    n_a, n_b = _n_usable(sub_a), _n_usable(sub_b)
    if min(n_a, n_b) < 2:                    # empty subgroup / ROI -> no model to fit
        return _empty_result('lmm', f"too few trials ({labels[0]}: {n_a}, {labels[1]}: {n_b})",
                             (sub_a, sub_b))
    return lmm_condition_test(sub_a, sub_b, labels, random=('participant', 'electrode'))


def vs_zero_test(sub):
    """One condition's power against its baseline (0): mixed model with random intercepts for participant
    and electrode (`lmm_vs_zero`)."""
    n = _n_usable(sub)
    if n < 2:                                # empty subgroup / ROI -> no model to fit
        return _empty_result('lmm', f"too few trials ({n})", (sub,))
    return lmm_vs_zero(sub, random=('participant', 'electrode'))


def paired_t_per_channel(activity, baseline, select, min_trials_ttest=3):
    """Paired t per channel over the trials selected in `select` [n_trials, n_channels].
    Channels with fewer than min_trials_ttest usable trials return NaN instead of a garbage t."""
    t_out = np.full(activity.shape[1], np.nan)
    p_out = np.full(activity.shape[1], np.nan)
    n_out = np.zeros(activity.shape[1], dtype=int)
    for ch in range(activity.shape[1]):
        m = select[:, ch]
        n_out[ch] = m.sum()
        if n_out[ch] >= min_trials_ttest:
            t_out[ch], p_out[ch] = ttest_rel(activity[m, ch], baseline[m, ch])
    return np.round(t_out, 2), p_out, n_out


def report_t(tag, t_vals, p_vals, names, n_used, min_trials_ttest = 3):
    finite = np.isfinite(t_vals)
    if not finite.any():
        print(f"     [{tag}] no channel had >= {min_trials_ttest} successful clean trials")
        return
    sig      = np.abs(t_vals[(p_vals < 0.05) & finite])
    smallest = f"{np.min(sig):.2f}" if sig.size else "n/a"
    lo, hi   = np.nanargmin(t_vals), np.nanargmax(t_vals)
    print(f"     [{tag}] {int(((p_vals < 0.05) & finite).sum())}/{len(t_vals)} sig. "
          f"smallest sig: {smallest}, "
          f"{t_vals[lo]:.2f} ({names[lo]}) < t < {t_vals[hi]:.2f} ({names[hi]})")


# ============================== from functions/functions_plotting.py ==============================

def custom_redblue(strength=0.4, n=256):
    """Blue–white–red diverging colormap. strength: 0 (soft) .. 1 (extreme)."""
    s = np.clip(strength, 0, 1)
    white, gamma = 0.25 * s, 1 - 0.6 * s
    d = np.linspace(0, 1, n // 2)
    blues = plt.get_cmap('Blues_r')((1 - white) * (1 - d[::-1] ** gamma))[:, :3]
    reds  = plt.get_cmap('Reds')(white + (1 - white) * d ** gamma)[:, :3]
    return ListedColormap(np.vstack([blues, reds]), name='Diverging')


def _lighten(c, f=0.55):
    """Blend a colour toward white (f=0 -> unchanged, f=1 -> white)."""
    import matplotlib.colors as mcolors
    return tuple((1 - f) * np.array(mcolors.to_rgb(c)) + f)


class ZeroTickFormatter(ScalarFormatter):
    """Default tick formatting, except zero, which prints as '0' rather than '0.0' / '0.00'.

    Stateful (it binds to the axis it is attached to) -> give every axis its own instance.
    """

    def __call__(self, x, pos=None):
        return '0' if abs(x) < 1e-12 else super().__call__(x, pos)


def _p_stars(p):
    """p-value -> significance stars ('ns' if not significant / not finite)."""
    if not np.isfinite(p):
        return 'ns'
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'


def draw_power_violin(ax, d, color, conditions=('encoding', 'baseline', 'retrieval'),
                      x=None, jitter=0.06, rng=None, point_size=14, median_lw=2,
                      zero_line=True, baseline_correct=True, baseline_key='baseline',
                      ylim_to_dots=True, pad_frac=0.05, annotate_sig=True, sig_fontsize=15,
                      violin_alpha=0.35, dot_alpha=0.9, spaghetti_lw=1.4, sig_key='sig',
                      colors=None, y_ref=None, bridge_frac=0.15, ns_fontsize=None,
                      p_vs_zero=None, p_pairs=None, center='median', y_cap=None, annot_scale=1.0):
    """
    Draw one band's violin + spaghetti + points + median bars onto `ax` (no titles/spines/labels).

    d : dict condition -> [n_elecs] aligned per-electrode values, or None (nothing drawn).
    color : band colour; baseline is grey, encoding uses `color`, retrieval a lighter shade.
    colors : explicit per-condition colours, overriding that map (for condition names it
             doesn't know, e.g. success/failure). One entry per condition.
    y_ref  : (lo, hi) to place the stars, the bridge and the y-limits from, instead of this
             panel's own data range -- pass the same tuple to sibling panels so their
             significance annotations sit at one height.
    bridge_frac : height of the paired-comparison bridge above the data, as a fraction of the
             span; also the headroom `ylim_to_dots` leaves. Lower it for a tighter panel.
    center : black bar at each condition's 'median' | 'mean'.
    y_cap  : (bottom, top) | top | None; values beyond a limit are drawn as a triangle on it, labelled with the real value (labels stacked); centre bar and t-tests keep real values.
    annot_scale : multiplies every star / bridge offset (fractions of the span); < 1 on a taller axes keeps them at the same distance on the page.
    ns_fontsize : size of the 'ns' labels; defaults to sig_fontsize - 5 (floor 7).
    x : condition x-positions (default arange*0.7). Returns the electrode count n.
    baseline_correct : subtract each electrode's OWN baseline value (d[baseline_key]) from every
                       plotted condition, so each electrode is baseline-referenced (its baseline -> 0).
                       Needs d[baseline_key]; if absent, no correction is applied.
    ylim_to_dots : set the y-limits tight to the plotted dots' min/max (+/- pad_frac margin).
                   Per-band limits differ, so callers should NOT share y across bands.
    annotate_sig : draw compact significance stars (paired samples). Above each violin: a
                   one-sample t-test of the baseline-corrected values vs 0 (power != baseline).
                   Between adjacent conditions: a short bridge with a paired t-test (e.g. encoding
                   vs retrieval). Stars: *** p<.001, ** p<.01, * p<.05, else grey 'ns'.
    p_vs_zero / p_pairs : precomputed p-values to annotate instead of those t-tests -- one per
                   condition, and one per adjacent pair (len(conditions) - 1). Pass these when
                   the dots are per-electrode means but the test is not (e.g. the trial-level
                   mixed-effects models in `lmm_vs_zero` / `lmm_condition_test`, which respect
                   the participant/electrode/trial nesting the plotted means have averaged away).
                   None -> fall back to the t-test on the plotted values.
    outlines     : each condition's dots get a black outline where d['sig_<condition>'] is True
                   (per-electrode bool, that condition significant vs baseline, e.g. d['sig_encoding']).
                   The spaghetti darkens for electrodes significant in ANY condition. If no per-condition
                   masks exist, falls back to a single d[sig_key] mask for every condition; if that is
                   also absent, no outlines (all spaghetti light grey).
    """
    if x is None:
        x = np.arange(len(conditions)) * 0.7
    if rng is None:
        rng = np.random.default_rng(0)
    if zero_line:
        ax.axhline(0, color='black', lw=0.8, zorder=0)                 # power = 0 reference (the x-axis)
    cond_style  = {'baseline': 'grey', 'encoding': color, 'retrieval': _lighten(color)}
    cond_colors = (list(colors) if colors is not None
                   else [cond_style.get(c, color) for c in conditions])  # retrieval is lighter
    if d is None:
        return 0

    cols   = [np.asarray(d[c], dtype=float) for c in conditions]        # each [n_elecs], aligned
    base   = np.asarray(d[baseline_key], dtype=float) if (baseline_correct and baseline_key in d) else None
    finite = np.all(np.isfinite(cols + ([base] if base is not None else [])), axis=0)  # finite in every used column
    cols   = [c[finite] for c in cols]
    n      = int(finite.sum())

    if base is not None and n:                                         # subtract each electrode's OWN baseline
        cols = [c - base[finite] for c in cols]

    # per-condition significance (each condition vs baseline, e.g. d['sig_encoding']); fall back to a single 'sig' mask
    sig_cond = [np.asarray(d[f'sig_{c}'], dtype=bool)[finite] if f'sig_{c}' in d else None
                for c in conditions]
    if any(sc is not None for sc in sig_cond):
        sig_any = np.zeros(n, dtype=bool)
        for sc in sig_cond:
            if sc is not None:
                sig_any |= sc
    elif sig_key in d:                                                 # no per-condition masks -> one mask for all conditions
        sig_any  = np.asarray(d[sig_key], dtype=bool)[finite]
        sig_cond = [sig_any for _ in conditions]
    else:
        sig_any = None

    jit = [rng.uniform(-jitter, jitter, n) for _ in conditions]
    cap_lo, cap_hi = tuple(y_cap) if isinstance(y_cap, (tuple, list)) else (None, y_cap)   # scalar = top only
    lim_lo = -np.inf if cap_lo is None else float(cap_lo)
    lim_hi = np.inf if cap_hi is None else float(cap_hi)
    cap_up = [c > lim_hi for c in cols]                                 # real values above the top limit
    cap_dn = [c < lim_lo for c in cols]                                 # real values below the bottom limit
    shown  = [np.clip(c, lim_lo, lim_hi) for c in cols]                 # what gets drawn

    if n >= 2:                                                          # violins need >1 point (kept faint)
        parts = ax.violinplot(shown, positions=x, widths=0.5, showmeans=False,
                              showmedians=False, showextrema=False)
        for body, cc in zip(parts['bodies'], cond_colors):
            body.set_facecolor(cc); body.set_alpha(violin_alpha); body.set_zorder(2)

    for i in range(n):                                                  # spaghetti across conditions (dark grey if sig in any)
        si = bool(sig_any[i]) if sig_any is not None else False
        ax.plot([x[j] + jit[j][i] for j in range(len(conditions))],
                [shown[j][i] for j in range(len(conditions))],
                color=('darkgray' if si else 'lightgray'), alpha=(0.8 if si else 0.8),
                linewidth=spaghetti_lw, zorder=(1 if si else 1))   # same thickness, only colour differs

    for j, (vals, cc) in enumerate(zip(shown, cond_colors)):           # points + median bar (outline = sig in THIS condition)
        sc   = sig_cond[j]
        face = to_rgba(cc, dot_alpha)   # bake alpha in; a scalar alpha= would force 'none' edges opaque (all-black bug)
        pos  = x[j] + jit[j]
        up, dn = cap_up[j], cap_dn[j]
        sc   = np.zeros(n, dtype=bool) if sc is None else np.asarray(sc, dtype=bool)   # no significance info -> plain dots
        for m, edge, z in ((~sc, 'none', 3), (sc, 'black', 3.6)):     # non-significant behind, significant in front, outlined
            for mk, sel in (('o', m & ~up & ~dn), ('^', m & up), ('v', m & dn)):   # capped values as triangles at the limit
                ax.scatter(pos[sel], vals[sel], s=point_size * (1 if mk == 'o' else 1.6), marker=mk, facecolors=face,
                           edgecolors=edge, linewidths=0.8, zorder=z, clip_on=False)
        for lim, sel, step in ((lim_hi, up, -8), (lim_lo, dn, 8)):      # real values: leftmost point labelled on its left, the rest on the right
            if not sel.any():
                continue
            order = np.argsort(pos[sel])
            px, pv = pos[sel][order], cols[j][sel][order]
            if len(px) >= 2:
                ax.annotate(f'{pv[0]:.2f}', (px[0], lim), xytext=(-5, 0), textcoords='offset points', ha='right', va='center', fontsize=7, color='0.3')
                px, pv = px[1:], pv[1:]
            for k, vi in enumerate(pv):                                 # extra values stack inward from the limit
                ax.annotate(f'{vi:.2f}', (px[-1], lim), xytext=(5, k * step), textcoords='offset points', ha='left', va='center', fontsize=7, color='0.3')
        if n:
            med = np.mean(cols[j]) if center == 'mean' else np.median(cols[j])
            ax.plot([x[j] - 0.12, x[j] + 0.12], [med, med], 'k-', linewidth=median_lw, zorder=4)

    annotate = annotate_sig and n >= 2
    if n:
        allv   = np.concatenate(shown)
        lo, hi = float(np.min(allv)), float(np.max(allv))
        if y_ref is not None:            # place stars/bridge/ylim off a shared range instead of this
            lo, hi = float(y_ref[0]), float(y_ref[1])   # panel's own, so sibling panels line up
        span   = (hi - lo) or (abs(hi) or 1.0)
        pad    = pad_frac * span

    # ---- significance: vs-baseline stars at one height ('ns' nudged down), plus a low paired bridge above ----
    if annotate:
        ns_fs    = ns_fontsize if ns_fontsize else max(6, sig_fontsize - 7)   # 'ns' smaller than the stars
        span_a   = annot_scale * span                                  # span the star / bridge offsets are measured in
        star_y   = hi + 0.01 * span_a                                    # common height for the vs-baseline stars
        bridge_y = hi + bridge_frac * span_a                             # paired-comparison line, low above the stars
        for j, (xj, v) in enumerate(zip(x, cols)):                     # each condition vs 0
            p0 = (p_vs_zero[j] if p_vs_zero is not None                # precomputed (e.g. LMM) ...
                  else ttest_1samp(v, 0.0).pvalue if len(v) > 1 else np.nan)   # ... or one-sample t
            s = _p_stars(p0)
            if s == 'ns':                                              # same height as the stars, nudged down a bit
                ax.text(xj, star_y + 0.04 * span_a, s, ha='center', va='bottom', fontsize=ns_fs, color='0.5')
            else:
                ax.text(xj, star_y - 0.04 * span_a, s, ha='center', va='bottom', fontsize=sig_fontsize, color='k')
        for k, (a, b) in enumerate([(j, j + 1) for j in range(len(conditions) - 1)]):  # adjacent conditions
            s = _p_stars(p_pairs[k] if p_pairs is not None            # precomputed (e.g. LMM) or paired t
                         else ttest_rel(cols[a], cols[b]).pvalue)
            xa, xb  = x[a], x[b]
            shrink  = 0.22 * (xb - xa)                                 # a plain line spanning between the two stars
            ax.plot([xa + shrink, xb - shrink], [bridge_y, bridge_y], color='k', lw=1.0, clip_on=False)
            if s == 'ns': 
                ax.text((xa + xb) / 2, bridge_y, s, ha='center', va='bottom',                # stars sit right on the bridge
                    fontsize=(ns_fs if s == 'ns' else sig_fontsize), color=('0.5' if s == 'ns' else 'k'))
            else: 
                ax.text((xa + xb) / 2, bridge_y - 0.075 * span_a, s, ha='center', va='bottom',                # stars sit right on the bridge
                    fontsize=(ns_fs if s == 'ns' else sig_fontsize), color=('0.5' if s == 'ns' else 'k'))
            

    if ylim_to_dots and n:                                             # tight y-limits to the dots (+ headroom if annotated)
        ax.set_ylim(lo - pad, (hi + bridge_frac * annot_scale * span) if annotate else (hi + pad))
    return n


# ============================== from functions/source_data.py ==============================

TITLE_ROW, HEADER_ROW, FIRST_DATA_ROW = 1, 2, 3

GAP_COLUMNS = 1                 # empty columns between two panels


def _cell(value):
    """numpy scalar -> something openpyxl can store; empty cell for missing values."""
    if value is None: return None
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.integer, int)): return int(value)
    if isinstance(value, (np.bool_, bool)): return int(value)
    return str(value)


def unique_names(names):
    """Make column titles unique (a duplicate would silently drop a column)."""
    seen, out = {}, []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        out.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return out


class SourceData:
    """
    Collects the plotted values and writes them to the source-data workbook.

        source = SourceData(path)
        source.add('Figure 2', 'Fig 2c - HFA at movement onset', {'Time (s)': t, 'P01 ch1': y, ...})
        source.save()

    Panels of a figure that this run does not write are kept, so several analysis scripts can
    fill the same sheet: a panel is replaced when its title is written again, and left alone
    otherwise.
    """

    def __init__(self, path, autosave=False):
        self.path = Path(path)
        self._panels = {}                       # sheet -> [(panel title, {column title: values})]
        self.autosave = autosave                # True: write after every panel; a number: at most every n seconds
                                                # (off by default: rewriting the whole workbook costs ~30 s)
        self._wb = None                         # workbook kept in memory, so a save does not re-read it
        self._kept = {}                         # sheet -> the panels of other scripts, parsed once
        self._dirty = set()                     # sheets whose panels changed since the last write
        self._drop = {}                         # sheet -> title prefixes of saved panels to remove
        self._last_save = 0.0

    def drop(self, sheet, prefix):
        """Remove the saved panels of a sheet whose title starts with `prefix` (panels added in this run stay)."""
        self._drop.setdefault(sheet, []).append(prefix)
        self._panels.setdefault(sheet, [])
        self._dirty.add(sheet)
        return self

    def add(self, sheet, title, columns):
        """Add one panel with its plotted columns ({column title: 1-D values}) to a sheet."""
        values = [np.asarray(v).ravel() for v in columns.values()]
        self._panels.setdefault(sheet, []).append((title, dict(zip(unique_names(columns), values))))
        self._dirty.add(sheet)
        if self.autosave:                       # the file is complete after every panel, not only at the end
            interval = 0 if self.autosave is True else float(self.autosave)
            if time.time() - self._last_save >= interval:
                self.save(verbose=False)
                print(f"→ Source data [{sheet}]: {title}")
        return self

    def _workbook(self):
        """The workbook to write into, read from disk once and then kept in memory."""
        if self._wb is None:
            self._wb = load_workbook(self.path) if self.path.exists() else Workbook()
            default = self._wb['Sheet'] if 'Sheet' in self._wb.sheetnames else None   # sheet of a fresh workbook
            if default is not None and default.max_row == 1 and default['A1'].value is None:
                del self._wb['Sheet']
        return self._wb

    def save(self, verbose=True):
        """Write the collected panels, keeping the other sheets and the other panels of a sheet."""
        wb = self._workbook()

        for sheet in list(self._dirty):                 # only rebuild the sheets that gained a panel
            panels = self._panels[sheet]
            if sheet not in self._kept:                 # the panels of other scripts, read once per sheet
                self._kept[sheet] = read_panels(wb[sheet]) if sheet in wb.sheetnames else []
            written = {title for title, _ in panels}
            kept = [p for p in self._kept[sheet] if p[0] not in written and not p[0].startswith(tuple(self._drop.get(sheet, ())))]
            if sheet in wb.sheetnames: del wb[sheet]
            self._write_sheet(wb.create_sheet(sheet), sorted(panels + kept, key=lambda p: p[0]))
        self._dirty.clear()
        wb._sheets.sort(key=lambda ws: ws.title)

        # Write next to the target and move it into place, so a reader never sees a half-written
        # file: with autosave the workbook is rewritten often, and it takes seconds to serialize.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f'.{self.path.name}.tmp')
        wb.save(tmp)
        os.replace(tmp, self.path)
        self._last_save = time.time()
        if not verbose: return
        for sheet, panels in self._panels.items():
            print(f"Source data [{sheet}]: {', '.join(t for t, _ in panels)}")
        print(f"Source data -> {self.path}")

    @staticmethod
    def _write_sheet(ws, panels):
        titles, headers, columns = [], [], []
        for i, (title, cols) in enumerate(panels):
            if i:                                                       # empty column between panels
                titles += [None]*GAP_COLUMNS; headers += [None]*GAP_COLUMNS; columns += [None]*GAP_COLUMNS
            titles += [title] + [None]*(len(cols)-1)
            headers += list(cols)
            columns += list(cols.values())

        ws.append(titles)
        ws.append(headers)
        n_rows = max((len(c) for c in columns if c is not None), default=0)
        for r in range(n_rows):
            ws.append([None if c is None or r >= len(c) else _cell(c[r]) for c in columns])

        # Cosmetics: bold titles, frozen header, readable column width
        for row in (ws[TITLE_ROW], ws[HEADER_ROW]):
            for cell in row: cell.font = Font(bold=True)
        ws.freeze_panes = ws.cell(row=FIRST_DATA_ROW, column=1)
        for i, header in enumerate(headers, start=1):
            if header is not None:
                ws.column_dimensions[get_column_letter(i)].width = min(max(12, len(str(header)) + 2), 40)


def split_panels(titles, headers):
    """Column ranges of the panels in a sheet, as [(title, first column, last column + 1)]."""
    blocks = []
    for start, title in enumerate(titles):
        if title is None: continue
        end = start
        while end < len(headers) and headers[end] is not None: end += 1
        blocks.append((title, start, end))
    return blocks


def _trim(column):
    """Drop the padding a shorter column got when the panel was written."""
    column = list(column)
    while column and column[-1] is None: column.pop()
    return column


def read_panels(ws):
    """All panels of a worksheet as [(title, {column title: values})], for merging on save."""
    rows = ws.iter_rows(max_row=HEADER_ROW, values_only=True)
    titles, headers = (list(next(rows, ())) for _ in range(HEADER_ROW))
    panels = []
    for title, start, end in split_panels(titles, headers):      # one block of columns at a time
        columns = ws.iter_cols(min_col=start+1, max_col=end, min_row=FIRST_DATA_ROW, values_only=True)
        panels.append((title, {headers[c]: np.array(_trim(col), dtype=object)
                               for c, col in zip(range(start, end), columns)}))
    return panels


class SourceDataReader:
    """
    Reads the panels back out of the source-data workbook:

        panel = SourceDataReader(path).panel('Figure 2', 'Fig 2c - HFA at movement onset')
        time, channels = panel['Time (s)'], {k: v for k, v in panel.items() if k != 'Time (s)'}
    """

    def __init__(self, path):
        self.path = Path(path)
        self._layouts = {}

    def _layout(self, sheet):
        """Titles and column titles of a sheet (its first two rows), read once per sheet."""
        if sheet not in self._layouts:
            wb = load_workbook(self.path, read_only=True, data_only=True)
            if sheet not in wb.sheetnames:
                wb.close(); raise KeyError(f"No sheet '{sheet}' in {self.path}")
            rows = wb[sheet].iter_rows(max_row=HEADER_ROW, values_only=True)
            self._layouts[sheet] = tuple(list(next(rows, ())) for _ in range(HEADER_ROW))
            wb.close()
        return self._layouts[sheet]

    def panels(self, sheet):
        """Titles of all panels stored in a sheet."""
        return [t for t in self._layout(sheet)[TITLE_ROW-1] if t is not None]

    def panel(self, sheet, title):
        """One panel as {column title: values}, in the order the columns were written."""
        titles, headers = self._layout(sheet)
        blocks = {t: (start, end) for t, start, end in split_panels(titles, headers)}
        if title not in blocks:
            raise KeyError(f"No panel '{title}' in sheet '{sheet}'. Available: {self.panels(sheet)}")
        start, end = blocks[title]

        wb = load_workbook(self.path, read_only=True, data_only=True)   # read this block of columns only
        columns = [[] for _ in range(end - start)]
        for row in wb[sheet].iter_rows(min_row=FIRST_DATA_ROW, min_col=start+1, max_col=end, values_only=True):
            for i, column in enumerate(columns):
                column.append(row[i] if i < len(row) else None)
        wb.close()

        panel = {}
        for c, column in zip(range(start, end), columns):
            column = _trim(column)                                       # drop the padding of shorter columns
            try:
                panel[headers[c]] = np.array([np.nan if v is None else float(v) for v in column])
            except (TypeError, ValueError):
                panel[headers[c]] = np.array(column, dtype=object)
        return panel


# ============================== from functions/functions_timedomain.py and functions/functions.py ==============================


def load_timedomain(participant, timedomain_dir, with_segments=False, with_rate=False):
    """Load one participant's time-domain pickle. The segments are the bulk of the file
    (~80-420 MB), so they are dropped unless asked for; the ripple RATE arrays are the same size
    again and are dropped on the same terms. The ripple counts and events are small and always kept."""
    with open(os.path.join(timedomain_dir, f'{participant}_timedomain.pkl'), 'rb') as f:
        d = pickle.load(f)
    if not with_segments:
        for k in ('encoding_segment', 'retrieval_segment'):
            d.pop(k, None)
    if not with_rate:
        for k in ('ripple_rate_encoding', 'ripple_rate_retrieval'):
            d.pop(k, None)
    if not (with_segments and with_rate):
        gc.collect()
    return d


def condition_mask(success, difficulty, cond):
    """Boolean trial mask for gc_condition. Load is trial_difficulty (0 = low, 1 = high),
    the definition from trial_is_hard() in functions.py."""
    masks = {'all':     np.ones(len(success), bool),
             'success': success == 1,
             'failure': success == 0,
             'low':     difficulty == 0,
             'high':    difficulty == 1}
    if cond not in masks:
        raise ValueError(f"Unknown gc_condition {cond!r} (use {'/'.join(masks)})")
    return masks[cond]


def _gls_blocks(y, Zs, v_pt, v_a, v_b, scale):
    """Per-participant c = 1'V^-1 y and d = 1'V^-1 1, the sufficient statistics of the GLS
    intercept. V is block diagonal by participant, so a sign flip of one participant flips only
    that block's c and leaves every d untouched."""
    from scipy.linalg import cho_factor, cho_solve
    c = np.empty(len(Zs))
    d = np.empty(len(Zs))
    for g, (rows, Za, Zb) in enumerate(Zs):
        ng = len(rows)
        V = scale * np.eye(ng) + v_pt * np.ones((ng, ng))
        V += v_a * (Za @ Za.T) + v_b * (Zb @ Zb.T)
        one = np.ones(ng)
        cf = cho_factor(V + 1e-12 * np.eye(ng))
        c[g] = one @ cho_solve(cf, y[rows])
        d[g] = one @ cho_solve(cf, one)
    return c, d


def _pair_design(pt, cha, chb):
    """Row indices and the two electrode indicator matrices for each participant."""
    out = []
    for g in sorted(set(pt)):
        rows = np.flatnonzero(np.asarray(pt) == g)
        a, b = np.asarray(cha)[rows], np.asarray(chb)[rows]
        Za = (a[:, None] == np.unique(a)[None, :]).astype(float)
        Zb = (b[:, None] == np.unique(b)[None, :]).astype(float)
        out.append((rows, Za, Zb))
    return out


def _lme_fit_point(y, pt, cha, chb, random):
    """One REML fit of  y ~ 1  with the requested random intercepts, at a single point.
    `random` is any subset of ('participant', 'elec_a', 'elec_b'); electrode labels must already
    be unique across participants, so an electrode term is nested in its participant either way.
    Returns (estimate, se, v_pt, v_a, v_b, scale)."""
    import warnings
    import pandas as pd
    import statsmodels.formula.api as smf
    df = pd.DataFrame({'y': np.asarray(y, float), 'pt': pt, 'ea': cha, 'eb': chb})
    vc = {}
    if 'elec_a' in random: vc['ea'] = '0 + C(ea)'
    if 'elec_b' in random: vc['eb'] = '0 + C(eb)'
    if 'participant' in random:
        groups, re_formula = df['pt'], '1'
    else:
        groups, re_formula = pd.Series('all', index=df.index), '0'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = smf.mixedlm('y ~ 1', df, groups=groups, re_formula=re_formula,
                          vc_formula=vc or None).fit(reml=True, method='lbfgs')
    names = list(res.model.exog_vc.names) if vc else []
    var = dict(zip(names, np.asarray(res.vcomp, float)))
    v_pt = float(np.asarray(res.cov_re)[0, 0]) if 'participant' in random else 0.0
    return (float(res.params['Intercept']), float(res.bse['Intercept']),
            v_pt, float(var.get('ea', 0.0)), float(var.get('eb', 0.0)), float(res.scale))


def lme_wald(D, pt, cha, chb, random=('participant', 'elec_a', 'elec_b'), verbose=True):
    """Per-point mixed model over the PAIRS, reporting the model's own Wald statistic for the
    mean contrast. No participant-level permutation, so nothing is reduced to n_participants
    exchangeable units and there is no 1/(2^n_pt + 1) floor on the p-value.

    The random intercepts absorb the fact that the same electrode recurs in many pairs, so pairs
    sharing an electrode stop counting as independent evidence; what survives is the within-pair
    contrast. `random` selects which levels to include, so factors can be dropped.

    Returns a dict with est, se, z, p_z, df_satt, p_satt and the fitted variance components, each
    [n_points]. p_z is the normal reference statsmodels reports (the convention the spaghetti
    LMMs use); p_satt applies a Satterthwaite-style effective df computed from the per-participant
    GLS weights, which is the more conservative reading of the same fit."""
    D = np.asarray(D, float)
    n_x = D.shape[1]
    Zs = _pair_design(pt, cha, chb)
    est = np.empty(n_x); se = np.empty(n_x); dfs = np.empty(n_x)
    comps = np.empty((n_x, 4))
    prev, n_fail = None, 0
    for j in range(n_x):
        try:
            out = _lme_fit_point(D[:, j], pt, cha, chb, random)
        except Exception:
            out, n_fail = prev, n_fail + 1
            if out is None:
                raise
        prev = out
        est[j], se[j] = out[0], out[1]
        comps[j] = out[2:]
        _c, d = _gls_blocks(D[:, j], Zs, *out[2:])
        dfs[j] = max((d.sum() ** 2) / (d ** 2).sum() - 1, 1.0)
    if verbose and n_fail:
        print(f"  NB {n_fail}/{n_x} points did not converge - the neighbouring fit was reused")
    z = est / se
    from scipy.stats import norm
    return dict(est=est, se=se, z=z, p_z=2 * norm.sf(np.abs(z)),
                df_satt=dfs, p_satt=2 * _tdist.sf(np.abs(z), dfs),
                var_pt=comps[:, 0], var_a=comps[:, 1], var_b=comps[:, 2], var_resid=comps[:, 3])


# ============================== from functions/functions_plotting.py ==============================

def sig_outline(ax, x, y, mask, boxy=True, color='k', linewidth=1.0, **kw):
    """Outline the True cells of `mask` on a map drawn with pcolormesh at centres x, y.

    boxy=True walks the cell boundaries, so the outline runs along pixel edges and encloses exactly
    the bins that were called significant. contour() instead interpolates between cell centres, so
    its line cuts diagonally through the very cells it is meant to separate - which is wrong here,
    because a bin is either in the mask or it is not.

    mask is [len(y), len(x)], matching the Z that pcolormesh was given. Returns the added artist."""
    def _edges(c):
        c = np.asarray(c, float)
        if len(c) == 1:
            return np.array([c[0] - 0.5, c[0] + 0.5])
        e = np.empty(len(c) + 1)
        e[1:-1] = 0.5 * (c[:-1] + c[1:])
        e[0] = c[0] - (c[1] - c[0]) / 2
        e[-1] = c[-1] + (c[-1] - c[-2]) / 2
        return e

    m = np.asarray(mask, bool)
    if not boxy:
        return ax.contour(x, y, m.astype(float), levels=[0.5], colors=color, linewidths=linewidth, **kw)
    ex, ey = _edges(x), _edges(y)
    segs = []
    for i, j in zip(*np.where(m)):
        if j == 0 or not m[i, j - 1]:
            segs.append([(ex[j], ey[i]), (ex[j], ey[i + 1])])
        if j == m.shape[1] - 1 or not m[i, j + 1]:
            segs.append([(ex[j + 1], ey[i]), (ex[j + 1], ey[i + 1])])
        if i == 0 or not m[i - 1, j]:
            segs.append([(ex[j], ey[i]), (ex[j + 1], ey[i])])
        if i == m.shape[0] - 1 or not m[i + 1, j]:
            segs.append([(ex[j], ey[i + 1]), (ex[j + 1], ey[i + 1])])
    lc = LineCollection(segs, colors=color, linewidths=linewidth, **kw)
    lc.set_zorder(kw.pop('zorder', 5))
    return ax.add_collection(lc)


def _spectral_gc(A, SIG, freqs, fs):
    """Geweke's frequency decomposition of bivariate Granger causality, in nats.

    A    [p, 2, 2]  A[k] is the lag-(k+1) coefficient matrix of the fitted VAR
    SIG  [2, 2]     residual covariance of that VAR, cross-term included
    freqs           frequencies (Hz) to evaluate at; fs is the sampling rate

    Returns (f_01, f_10): directed influence 0->1 and 1->0 at each frequency. Same units as
    the time-domain GC - the time-domain value is the MEAN of this curve over 0..Nyquist,
    which the sweep checks numerically before anything is stored.

        f_(x->y)(w) = ln[ S_yy(w) / ( S_yy(w) - (Sig_xx - Sig_xy^2/Sig_yy)|H_yx(w)|^2 ) ]

    Note the curve is evaluated on whatever grid is asked for, but it cannot express detail
    finer than fs/p Hz - the model's memory sets the resolution, not the grid."""
    p = A.shape[0]
    w = 2 * np.pi * np.asarray(freqs, dtype=float) / fs
    E = np.exp(-1j * np.outer(w, np.arange(1, p + 1)))            # [n_f, p]
    Af = np.eye(2)[None] - np.einsum('fk,kij->fij', E, A)         # I - sum_k A_k e^{-iwk}
    H = np.linalg.inv(Af)                                          # transfer function
    S = H @ SIG @ H.conj().transpose(0, 2, 1)                      # spectral density
    out = {}
    for tgt, src in ((1, 0), (0, 1)):
        Sii  = S[:, tgt, tgt].real
        cond = SIG[src, src] - SIG[tgt, src] ** 2 / SIG[tgt, tgt]  # partial residual variance
        den  = Sii - cond * np.abs(H[:, tgt, src]) ** 2
        out[(src, tgt)] = np.log(np.maximum(Sii, 1e-300) / np.maximum(den, 1e-300))
    return out[(0, 1)], out[(1, 0)]


def band_gc_shuffled(X, p, perms, freqs, fs, fmask):
    """Band spectral GC both ways for every pairing of B's trials (from network.ipynb). X [n_trials, 2, T]: 0 = A, 1 = B.
    perms: list of trial orders for B; np.arange(n) gives the observed GC. Only the A-B cross-terms of the VAR's Gram matrix
    depend on the pairing, so they are computed once and each shuffle sums its own. Returns [len(perms), 2]: (A -> B, B -> A), nats."""
    n, _, T = X.shape
    rows, k = T - p, 2 * p + 1
    La = np.stack([X[:, 0, p - j:T - j] for j in range(1, p + 1)], axis=-1)
    Lb = np.stack([X[:, 1, p - j:T - j] for j in range(1, p + 1)], axis=-1)
    ya, yb = X[:, 0, p:], X[:, 1, p:]
    N = n * rows
    AA, BB = np.einsum('irk,irl->kl', La, La), np.einsum('irk,irl->kl', Lb, Lb)
    ABx = (La.transpose(0, 2, 1).reshape(n * p, rows) @ Lb.transpose(1, 0, 2).reshape(rows, n * p)).reshape(n, p, n, p)
    Bya = np.einsum('jrl,ir->ijl', Lb, ya)
    Ayb = np.einsum('irk,jr->ijk', La, yb)
    yab = ya @ yb.T
    G = np.zeros((k, k)); C = np.zeros((k, 2))
    G[:p, :p], G[p:2 * p, p:2 * p], G[-1, -1] = AA, BB, N
    G[:p, -1] = G[-1, :p] = La.sum((0, 1)); G[p:2 * p, -1] = G[-1, p:2 * p] = Lb.sum((0, 1))
    C[:p, 0], C[-1, 0] = np.einsum('irk,ir->k', La, ya), ya.sum()
    C[p:2 * p, 1], C[-1, 1] = np.einsum('irk,ir->k', Lb, yb), yb.sum()
    yy = np.array([(ya ** 2).sum(), (yb ** 2).sum()])
    ii = np.arange(n)
    fband = np.asarray(freqs)[fmask]
    out = np.full((len(perms), 2), np.nan)
    for m, pi in enumerate(perms):
        AB = ABx[ii, :, pi, :].sum(axis=0)
        G[:p, p:2 * p], G[p:2 * p, :p] = AB, AB.T
        C[p:2 * p, 0], C[:p, 1] = Bya[ii, pi].sum(axis=0), Ayb[ii, pi].sum(axis=0)
        try:
            coef = np.linalg.solve(G, C)
        except np.linalg.LinAlgError:
            continue
        _yab = yab[ii, pi].sum()
        SIG = (np.array([[yy[0], _yab], [_yab, yy[1]]]) - C.T @ coef) / (N - k)
        A = np.stack([coef[:p], coef[p:2 * p]], axis=-1)
        _fa, _fb2 = _spectral_gc(A, (SIG + SIG.T) / 2, fband, fs)
        out[m] = _fa.mean(), _fb2.mean()
    return out
