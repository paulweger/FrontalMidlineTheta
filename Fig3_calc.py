"""
Plotting values for Fig 3, written to the Fig3 sheet of Data/Saved_values/Source_data.xlsx.
Run Preprocessing/basic_calculations.py first.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')                                             # one BLAS thread, set before numpy loads: the many small mixed-model fits run ~45x faster
import pickle
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ttest_ind, ttest_1samp, binomtest, ks_2samp
from sklearn.decomposition import PCA
from functions import (roi_int_for, nanmean_quiet, nanstd_quiet, vs_zero_test, condition_test,
                       variable_freq_gaussian, SourceData)


########## Parts ##########
calc_load_channels = False          # True | False  (Fig3b)
calc_distribution  = True           # True | False  (Fig3c)
calc_spaghetti     = False          # True | False  (Fig3d)
calc_pca           = False          # True | False  (Fig3e)
calc_condbp        = False          # True | False  (Fig3f)
calc_spectrum      = False          # True | False  (Fig3g)
########## Data ###########
code_dir          = os.path.dirname(os.path.abspath(__file__))
memory_dir        = os.path.dirname(code_dir)
data_dir          = os.path.join(memory_dir, 'Data')
elecloc_directory = os.path.join(data_dir, 'Electrode_locations')
final_directory   = os.path.join(data_dir, 'Saved_values')
imaging_directory = os.path.join(os.path.dirname(memory_dir), 'Imaging')    # LOCAL/DATA/Imaging
participant_array = [f'P{i:02d}' for i in range(1, 15)]                      # P01 - P14
imaging_id = dict(zip(participant_array, ['kh089', 'kh091', 'kh092', 'kh093', 'kh095', 'kh096', 'kh097',
                                          'kh098', 'kh099', 'kh100', 'kh101', 'kh102', 'kh103', 'kh107']))   # imaging folders keep the kh names
###########################
source = SourceData(os.path.join(final_directory, 'Source_data.xlsx'))        # panels of parts that are switched off stay in the sheet
sheet_name = 'Fig3'
phases = ('encoding', 'retrieval')
fs, ENCODING_S = 1024, 3.5
roi_names = {0: 'Rest', 1: 'Hippocampus', 2: 'ACC', 3: 'dmPFC', 4: 'dlPFC', 5: 'SMA'}
cortex = [2, 3, 4, 5]                                                          # ACC, dmPFC, dlPFC, SMA
mask_keys = ('select_trial_success', 'select_trial_failure', 'select_easy_correct_trials', 'select_hard_correct_trials')
load_conds = {'Low': 'select_easy_correct_trials', 'High': 'select_hard_correct_trials'}   # correct trials only
gauss_sigma = lambda s: s * fs / (2 * 1.95)                                    # s holds 95% of the Gaussian
print("Starting")

######################## Shared data: theta power of the cortical electrodes ########################
# data[pid]: channels, roi, select_* masks [n_trials, n_ch], 'raw' (encoding) and 'smooth' / 'smooth_retr' (1.5 s Gaussian) [n_trials, time, n_ch]
need_raw = calc_load_channels or calc_distribution or calc_spaghetti
need_smooth = calc_pca or calc_condbp
data, time = {}, {}
for pid in participant_array if (need_raw or need_smooth) else []:
    with open(os.path.join(final_directory, 'bandpower', 'theta', f'{pid}_bandpower_theta.pkl'), 'rb') as f:
        r = pickle.load(f)
    channels = np.array([str(c).strip() for c in r['channels']])
    roi = roi_int_for(pid, channels, elecloc_directory)
    keep = np.isin(roi, cortex)
    if keep.any():
        d = {'all_channels': channels, 'keep': keep, 'channels': channels[keep], 'roi': roi[keep], **{k: np.asarray(r[k], bool)[:, keep] for k in mask_keys}}
        for ph, key in (('encoding', 'smooth'), ('retrieval', 'smooth_retr')):
            time[ph] = np.asarray(r[f'{ph}_time'], float)
            seg = np.asarray(r[f'{ph}PowerSegment'][:, :, keep], np.float32)   # a trial is either fully clean or fully NaN
            if need_smooth:
                d[key] = gaussian_filter1d(seg, gauss_sigma(1.5), axis=1).astype(np.float16)
            if need_raw and ph == 'encoding':
                d['raw'] = seg.astype(np.float16)
        data[pid] = d
    del r
enc_time = time.get('encoding')
print(f"Data: theta, {sum(len(d['channels']) for d in data.values())} electrodes in ROIs {cortex}\n")


def window_power(d, window, sel=slice(None)):
    """Mean encoding power over a window -> [n_trials, n_sel] (segment already baseline-corrected)."""
    w = (enc_time >= window[0]) & (enc_time <= window[1])
    return nanmean_quiet(np.asarray(d['raw'][:, w][:, :, sel], np.float32), axis=1)


def phase_window(ph, window):
    """Sample mask of a (start, stop) window on a phase's saved axis; says so when the window runs past it."""
    t = time[ph]
    if window[0] < t[0] - 1 / fs or window[1] > t[-1] + 1 / fs:
        print(f"  note: {ph} window {window} runs past the saved axis {t[0]:g} .. {t[-1]:.2f}s -> cut to it")
    return (t >= window[0]) & (t <= window[1])


def theta_responsive(pid, channels):
    """Theta power vs baseline p < 0.05 (uncorrected) in encoding or retrieval, from the basic_calculations t-values."""
    ok = np.zeros(len(channels), bool)
    for ph in phases:
        f = np.load(os.path.join(final_directory, 'tvalues', ph, 'theta', f'{pid}_tvalues_theta.npz'), allow_pickle=True)
        p = dict(zip((str(c).strip() for c in f['chanNames']), f['pvalues']))
        ok |= np.array([p.get(ch, np.nan) < 0.05 for ch in channels])
    return ok


def acc_dmpfc_responsive(pid, d):
    """Electrodes of Fig3e / Fig3f: ACC and dmPFC, theta-responsive."""
    return np.isin(d['roi'], [2, 3]) & theta_responsive(pid, d['channels'])


######################## Load channels (Fig3b) ########################
# Per electrode: Welch t-test high vs low load (correct trials) on the 3-6 s power, p < 0.05 uncorrected
if calc_load_channels:
    elec = {'pid': [], 'channel': [], 'roi': [], 't': [], 'p': []}
    for pid, d in data.items():
        power = window_power(d, (3.0, 6.0))
        hard, easy = d['select_hard_correct_trials'], d['select_easy_correct_trials']
        for ci in range(len(d['channels'])):
            a, b = power[hard[:, ci], ci], power[easy[:, ci], ci]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            tv, pv = ttest_ind(a, b, equal_var=False) if min(a.size, b.size) >= 3 else (np.nan, np.nan)
            for k, v in (('pid', pid), ('channel', d['channels'][ci]), ('roi', d['roi'][ci]), ('t', tv), ('p', pv)):
                elec[k].append(v)
    elec = {k: np.asarray(v) if k in ('pid', 'channel') else np.asarray(v, float) for k, v in elec.items()}
    tested = np.isfinite(elec['p'])
    lc_sig = tested & (elec['p'] < 0.05)

    # ---- Fig3b: % significant per ROI, largest first (the n's are the bar labels) ----
    bars = []
    for r in cortex:
        m = tested & (elec['roi'] == r)
        if m.any():
            p_chance = binomtest(int(lc_sig[m].sum()), int(m.sum()), 0.05, alternative='greater').pvalue   # more significant electrodes than alpha predicts
            bars.append((roi_names[r], 100 * lc_sig[m].sum() / m.sum(), int(lc_sig[m].sum()), int(m.sum()), p_chance))
            print(f"Fig3b {roi_names[r]:12s} {lc_sig[m].sum():3d} / {m.sum():3d} ({bars[-1][1]:.1f}%), {int((lc_sig & m & (elec['t'] > 0)).sum())} high > low, p vs chance={p_chance:.3g}")
    bars.sort(key=lambda b: -b[1])
    print(f"Fig3b total: {lc_sig.sum()} / {tested.sum()} electrodes, theta 3-6s, uncorrected, alpha 0.05\n")
    source.add(sheet_name, 'Fig3b: load channels (%) per region', {
        'Region': [b[0] for b in bars], '% significant': [b[1] for b in bars], 'n significant': [b[2] for b in bars],
        'n tested': [b[3] for b in bars], 'p (vs chance 5%)': [b[4] for b in bars]})


######################## Distribution (Fig3c) ########################
# Per electrode: Pearson r of the trial-averaged 0-3 s trace (successful trials) vs time, per-trial slopes tested vs 0;
# position = |x| (medial -> lateral) of the warped electrode coordinates
if calc_distribution:
    pos_all, r_all, t_all, p_all = [], [], [], []
    w = (enc_time >= 0.0) & (enc_time <= 3.0)
    tw = enc_time[w] - enc_time[w].mean()
    brain_dir = os.path.join(final_directory, 'brainplot')
    os.makedirs(brain_dir, exist_ok=True)
    for pid, d in data.items():
        m = loadmat(os.path.join(imaging_directory, imaging_id[pid], 'elecs', 'elecs_all_warped.mat'))
        coords = dict(zip([str(np.ravel(nm)[0]).strip() for nm in m['anatomy'][:, 0]], np.asarray(m['elecmatrix'], float)))
        r_ch, t_ch, p_ch, n_ch = (np.full(len(d['channels']), np.nan) for _ in range(4))   # per electrode, NaN = not fitted
        for ci in range(len(d['channels'])):
            y = np.asarray(d['raw'][:, w, ci], np.float32)[d['select_trial_success'][:, ci]]
            y = y[np.isfinite(y).all(axis=1)]
            if len(y) < 2:
                continue
            yc = y - y.mean(axis=1, keepdims=True)
            tv, pv = ttest_1samp(yc @ tw / np.sum(tw ** 2), 0.0)
            r_ch[ci] = np.corrcoef(tw, y.mean(axis=0))[0, 1]
            t_ch[ci], p_ch[ci], n_ch[ci] = tv, pv, len(y)
            if d['channels'][ci] in coords:                                    # the distribution needs a position, the brainplot file does not
                pos_all.append(coords[d['channels'][ci]][0]), r_all.append(r_ch[ci]), t_all.append(tv), p_all.append(pv)
        out = {k: np.full(len(d['all_channels']), np.nan) for k in ('r', 't', 'p', 'n')}   # every channel of the participant, NaN where not fitted
        for k, v in (('r', r_ch), ('t', t_ch), ('p', p_ch), ('n', n_ch)):
            out[k][d['keep']] = v
        np.savez(os.path.join(brain_dir, f'{pid}_ramping_theta.npz'), chanNames=d['all_channels'], tvalues=out['r'], pvalues=out['p'],
                 r=out['r'], tvalues_r=out['t'], n_trials=out['n'], band='theta', window=np.array((0.0, 3.0)), trials='success', alpha=0.05, r_mode='average', smoothed=False)
    print(f"Fig3c: saved {len(data)} files -> {brain_dir}/<participant>_ramping_theta.npz")
    pos_all, r_all, p_all = np.abs(np.asarray(pos_all, float)), np.asarray(r_all, float), np.asarray(p_all, float)

    # ---- coordinates per category (the plot builds the distributions); two-sample Kolmogorov-Smirnov between the categories ----
    sig = p_all < 0.05
    y_pos, y_neg = pos_all[sig & (r_all > 0)], pos_all[sig & (r_all < 0)]
    p_pn, p_pa, p_na = (ks_2samp(a, b).pvalue for a, b in ((y_pos, y_neg), (y_pos, pos_all), (y_neg, pos_all)))
    print(f"Fig3c: {pos_all.size} electrodes, Pearson r 0-3s, sig up {y_pos.size} (median {np.median(y_pos):.1f}), "
          f"down {y_neg.size} (median {np.median(y_neg):.1f}), all median {np.median(pos_all):.1f}; KS p pos vs neg={p_pn:.3g}, pos vs all={p_pa:.3g}, neg vs all={p_na:.3g}\n")

    source.drop(sheet_name, 'Fig3c:')
    source.add(sheet_name, 'Fig3c: theta ramping electrode positions', {'All |x| (mm)': pos_all, 'Positive |x| (mm)': y_pos, 'Negative |x| (mm)': y_neg,
                                                                        'p (positive vs negative)': [p_pn], 'p (positive vs all)': [p_pa], 'p (negative vs all)': [p_na]})


######################## Spaghetti (Fig3d) ########################
# Per ROI: theta power 3-6 s after encoding onset, low vs high load (correct trials); LMM, random intercepts for participant and electrode
if calc_spaghetti:
    source.drop(sheet_name, 'Fig3d:')                                          # old blocks must not linger next to the new ones
    for roi in (3, 2, 4, 5):
        # Long table per condition: one row per (trial, electrode)
        rows = {c: {k: [] for k in ('participant', 'channel', 'trial', 'power')} for c in load_conds}
        for pid, d in data.items():
            sel = d['roi'] == roi
            if sel.any():
                power = window_power(d, (3.0, 6.0), sel)
                for c, k in load_conds.items():
                    ti, ci = np.nonzero(d[k][:, sel] & np.isfinite(power))
                    for key, v in (('participant', np.full(len(ti), pid)), ('channel', d['channels'][sel][ci]), ('trial', ti), ('power', power[ti, ci])):
                        rows[c][key].append(v)
        if not rows['Low']['power']:
            print(f"Fig3d {roi_names[roi]}: no electrodes")
            continue
        sub = {c: {k: np.concatenate(v) for k, v in dd.items()} for c, dd in rows.items()}
        p_vs0 = {c: vs_zero_test(sub[c])['pvalue'] for c in load_conds}
        p_pair = condition_test(sub['Low'], sub['High'], ('Low', 'High'))['pvalue']

        # ---- Fig3d: one value per electrode and condition (electrodes with both), p-values from the trial-level tests ----
        means = {}
        for c in load_conds:
            u = np.char.add(np.char.add(sub[c]['participant'].astype(str), '/'), sub[c]['channel'].astype(str))
            keys, inv = np.unique(u, return_inverse=True)
            means[c] = dict(zip(keys, np.bincount(inv, sub[c]['power']) / np.bincount(inv)))
        units = sorted(set(means['Low']) & set(means['High']))
        print(f"Fig3d theta {roi_names[roi]:12s}: {len(units)} electrodes, Low vs 0 p={p_vs0['Low']:.3g}, High vs 0 p={p_vs0['High']:.3g}, Low vs High p={p_pair:.3g}")
        source.add(sheet_name, f'Fig3d: theta power (z), trial load, {roi_names[roi]}', {'Low': [means['Low'][u] for u in units], 'High': [means['High'][u] for u in units],
                                                                                         'p Low vs 0': [p_vs0['Low']], 'p High vs 0': [p_vs0['High']], 'p Low vs High': [p_pair]})
    print()


######################## PCA (Fig3e) ########################
# Theta-responsive ACC + dmPFC electrodes; trial-averaged trace per load, encoding -0.5-6 s joined to retrieval -1.5-1.5 s,
# smoothed 1 s across the seam, 100 ms bins; 3 components fitted on both loads together
if calc_pca:
    wins = {'encoding': phase_window('encoding', (-0.5, 6.0)), 'retrieval': phase_window('retrieval', (-1.5, 1.5))}
    traces = {c: [] for c in load_conds}
    for pid, d in data.items():
        sel = acc_dmpfc_responsive(pid, d)
        for c, k in load_conds.items():
            parts = []
            for ph, key in (('encoding', 'smooth'), ('retrieval', 'smooth_retr')):
                seg = np.asarray(d[key][:, wins[ph]][:, :, sel], np.float32)
                parts.append(nanmean_quiet(np.where(d[k][:, None, sel], seg, np.nan), axis=0).T)   # [n_sel, time]
            traces[c].append(np.hstack(parts))
    seam_phase = np.repeat(phases, [wins[ph].sum() for ph in phases])
    seam_time = np.concatenate([time[ph][wins[ph]] for ph in phases])
    step = int(round(0.1 * fs))
    blocks = {}
    for c in load_conds:
        M = gaussian_filter1d(np.vstack(traces[c]), gauss_sigma(1.0), axis=1)  # runs across the seam, so the path stays continuous
        parts, times, labels = [], [], []
        for ph in phases:                                                      # bins never straddle the seam
            Mp, tp = M[:, seam_phase == ph], seam_time[seam_phase == ph]
            nb = tp.size // step
            parts.append(nanmean_quiet(Mp[:, :nb * step].reshape(Mp.shape[0], nb, step), axis=2))
            times.append(tp[:nb * step].reshape(nb, step).mean(axis=1)), labels.append(np.full(nb, ph))
        blocks[c] = np.hstack(parts)
        blk_time, blk_phase = np.concatenate(times), np.concatenate(labels)

    # ---- PCA: features = electrodes, samples = (load, time bin); both loads in one fit, so they share a space ----
    X = np.hstack([blocks[c] for c in load_conds])
    ok = np.isfinite(X).all(axis=1)
    model = PCA(n_components=3).fit(X[ok].T)
    scores = model.transform(X[ok].T)
    n_blk = blk_time.size
    enc_end = np.zeros(n_blk, int)
    enc_end[np.argmin(np.where(blk_phase == 'encoding', np.abs(blk_time - ENCODING_S), np.inf))] = 1
    var = 100 * model.explained_variance_ratio_
    print(f"Fig3e: {ok.sum()} electrodes (ACC, dmPFC) x {len(load_conds)} loads x {n_blk} bins, "
          f"variance explained " + ', '.join(f'PC{i + 1} {v:.1f}%' for i, v in enumerate(var)) + "\n")
    cols = {'Time (s)': blk_time, 'Phase': blk_phase, 'Encoding end': enc_end}
    for i, c in enumerate(load_conds):
        for k in range(3):
            cols[f'{c} PC{k + 1}'] = scores[i * n_blk:(i + 1) * n_blk, k]
    cols['Variance explained (%)'] = var
    source.add(sheet_name, 'Fig3e: theta PCA trajectory', cols)


######################## Conditional bandpower (Fig3f) ########################
# Theta-responsive ACC + dmPFC electrodes, trial average per electrode and load; per sample t-tests vs 0 and Low vs High (Welch), p < 0.05
if calc_condbp:
    for ph, key, window, x_name in (('encoding', 'smooth', (-0.2, 6.0), 'Time from encoding onset (s)'), ('retrieval', 'smooth_retr', (-1.5, 1.1), 'Time from last click (s)')):
        w = phase_window(ph, window)
        units = {c: [] for c in load_conds}                                    # [n_electrodes, time] per load
        n_elec = 0
        for pid, d in data.items():
            sel = acc_dmpfc_responsive(pid, d)
            n_elec += int(sel.sum())
            if not sel.any():
                continue
            seg = np.asarray(d[key][:, w][:, :, sel], np.float32)              # [n_trials, time, n_sel]
            for c, k in load_conds.items():
                units[c].append(nanmean_quiet(np.where(d[k][:, sel][:, None, :], seg, np.nan), axis=0).T)
        stacks = {c: np.vstack(v) for c, v in units.items()}
        cols = {x_name: time[ph][w]}
        p0 = {c: np.asarray(np.ma.filled(ttest_1samp(M, 0.0, axis=0, nan_policy='omit')[1], np.nan), float) for c, M in stacks.items()}
        pd_ = np.asarray(np.ma.filled(ttest_ind(stacks['Low'], stacks['High'], axis=0, equal_var=False, nan_policy='omit')[1], np.nan), float)
        for c, M in stacks.items():
            n = np.sum(np.isfinite(M), axis=0)
            cols[f'{c} mean'] = nanmean_quiet(M, axis=0)
            cols[f'{c} SEM'] = nanstd_quiet(M, axis=0) / np.sqrt(np.maximum(n, 1))
            cols[f'{c} significant'] = (p0[c] < 0.05).astype(int)
        cols['Low vs High significant'] = (pd_ < 0.05).astype(int)
        print(f"Fig3f {ph}: {n_elec} electrodes, {stacks['Low'].shape[0]} / {stacks['High'].shape[0]} electrodes (Low / High), "
              + ', '.join(f"{c} vs 0 {cols[f'{c} significant'].mean():.0%}" for c in load_conds) + f", Low vs High {cols['Low vs High significant'].mean():.0%} of samples")
        source.add(sheet_name, f'Fig3f: theta power by load {ph} (z)', cols)
    print()


######################## Spectrum (Fig3g) ########################
# Encoding z-spectrum per cortical ROI, successful trials, one trial-averaged spectrum per electrode, smoothed 2 * f**0.6 Hz
if calc_spectrum:
    units = {r: [] for r in cortex}
    for pid in participant_array:
        with open(os.path.join(final_directory, 'spectrum', f'{pid}_spectrum.pkl'), 'rb') as f:
            r = pickle.load(f)
        freqs = np.asarray(r['freqs'], float)
        roi = roi_int_for(pid, np.array([str(c).strip() for c in r['channels']]), elecloc_directory)
        z = np.where(np.asarray(r['select_trial_success'], bool)[:, None, :], np.asarray(r['encodingSpectrum_z_all'], np.float32), np.nan)   # [n_trials, n_freqs, n_ch]
        for rr in cortex:
            if (roi == rr).any():
                units[rr].append(nanmean_quiet(z[:, :, roi == rr], axis=0).T)
        del r, z
    cols = {'Frequency (Hz)': freqs}
    for rr in cortex:
        M = np.vstack(units[rr])
        M = variable_freq_gaussian(M[np.isfinite(M).any(axis=1)].T, freqs, 2.0, 0.6).T
        n = np.sum(np.isfinite(M), axis=0)
        p = np.asarray(ttest_1samp(M, 0.0, axis=0, nan_policy='omit')[1], float)
        cols[f'{roi_names[rr]} mean'] = nanmean_quiet(M, axis=0)
        cols[f'{roi_names[rr]} SEM'] = nanstd_quiet(M, axis=0) / np.sqrt(np.maximum(n, 1))
        cols[f'{roi_names[rr]} significant'] = (p < 0.05).astype(int)
        print(f"Fig3g {roi_names[rr]:12s} {M.shape[0]:4d} electrodes, {cols[f'{roi_names[rr]} significant'].mean():.0%} of frequencies p < 0.05")
    source.add(sheet_name, 'Fig3g: encoding spectrum (z)', cols)


######## Save ########
if calc_load_channels or calc_distribution or calc_spaghetti or calc_pca or calc_condbp or calc_spectrum:
    source.save()
