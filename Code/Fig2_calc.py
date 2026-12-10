"""
Plotting values for Fig 2, written to the Fig2 / SFig1 sheets of Data/Saved_values/Source_data.xlsx.
Run Preprocessing/basic_calculations.py first.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')                                             # one BLAS thread, set before numpy loads: the many small mixed-model fits run ~45x faster
import pickle
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, ttest_ind
from functions import (trial_statistics, success_by_load, click_hazard, load_mixed_model, success_mixed_model,
                       load_roi_spectrograms, spectro_sig_map, roi_lookup, roi_int_for, nanmean_quiet, nanstd_quiet,
                       stack_time, vs_zero_test, condition_test, variable_freq_gaussian, _smooth_time_gaussian, SourceData)


########## Parts ##########
calc_behavior       = False         # True | False  (Fig2a-d)
calc_spectrogram    = False         # True | False  (Fig2f top)
calc_bandpower      = False         # True | False  (Fig2f bottom)
calc_spaghetti      = False         # True | False  (Fig2g)
calc_paths          = False         # True | False  (SFig1: all reveal paths by load)
calc_hemi_spectrum  = True          # True | False  (SFig1: hippocampus spectrum, left vs right)
calc_hemi_spaghetti = True          # True | False  (SFig1: Fig2g per hemisphere)
########## Data ###########
code_dir          = os.path.dirname(os.path.abspath(__file__))
data_dir          = os.path.join(os.path.dirname(code_dir), 'Data')
marker_directory  = os.path.join(data_dir, 'Marker')
elecloc_directory = os.path.join(data_dir, 'Electrode_locations')
final_directory   = os.path.join(data_dir, 'Saved_values')
participant_array = [f'P{i:02d}' for i in range(1, 15)]                      # P01 - P14
###########################
source = SourceData(os.path.join(final_directory, 'Source_data.xlsx'))        # panels of parts that are switched off stay in the sheet
sheet_name, sfig_sheet = 'Fig2', 'SFig1'
phases = ('encoding', 'retrieval')
fs = 1024
HIPPOCAMPUS = 1                                                                # ROI code


def hemisphere(pid, channels):
    """'left' | 'right' per channel from the location CSV x coordinate (x > 0 = right), '' if missing."""
    x = pd.to_numeric(pd.Series([roi_lookup(pid, elecloc_directory, 'coord_x').get(str(ch).strip()) for ch in channels], dtype=object), errors='coerce').to_numpy(float)
    return np.where(x > 0, 'right', np.where(x < 0, 'left', ''))


def load_pickle(*parts):
    with open(os.path.join(final_directory, *parts), 'rb') as f:
        return pickle.load(f)


######################## Shared: behaviour from the marker files ########################
# Click times are not in the basic_calculations output, so behaviour comes from the same marker files it reads
stats_all = {}
for participant in (participant_array if calc_behavior or calc_paths else []):
    allmarker = np.load(os.path.join(marker_directory, f'{participant}_marker.npy'), allow_pickle=True).item()
    stats_all[participant] = trial_statistics(allmarker['marker'], allmarker['index'], fs=fs, encoding_seconds=3.5)
    print(f"  {participant}: {len(stats_all[participant]['success'])} trials, {stats_all[participant]['success'].sum()} successful")


######################## Behaviour (Fig2a-d) ########################
if calc_behavior:
    load_keys = ['low', 'high']

    # ---- Fig2a: overall success rate, one value per participant ----
    success_pct = np.array([100 * stats_all[p]['success'].mean() for p in participant_array])
    print(f"\nFig2a success: {success_pct.mean():.1f}% +-{success_pct.std(ddof=1):.1f} (median {np.median(success_pct):.1f}%)")

    # ---- Fig2b: success rate by load, one value per participant and load ----
    load = success_by_load(stats_all)
    load_pct = 100 * load['rate']                                              # [n_participants, 2] (low, high)
    mm_success = success_mixed_model(stats_all)                                # logistic: success ~ high + (1 + high | pid)
    print(f"Fig2b success low {np.nanmean(load_pct[:, 0]):.1f}%, high {np.nanmean(load_pct[:, 1]):.1f}%: OR(high/low)={mm_success['odds_ratio']:.3f}, p={mm_success['pvalue']:.4g}")

    # ---- Fig2c: completion time (encoding end -> last click) by load, successful trials only ----
    completion_trials = {c: {} for c in load_keys}                             # pid -> completion time (s) per successful trial
    for p, st in stats_all.items():
        t_done = (st['last_click'] - st['idx_end_encoding']) / fs
        for c, d in zip(load_keys, (0, 1)):
            completion_trials[c][p] = t_done[(st['success'] == 1) & (st['difficulty'] == d)]
    completion_pt = {c: np.array([completion_trials[c][p].mean() if completion_trials[c][p].size else np.nan for p in participant_array]) for c in load_keys}
    mm_done = load_mixed_model(completion_trials)                              # log(time) ~ high + (1 + high | pid)
    print(f"Fig2c completion low {np.nanmean(completion_pt['low']):.2f}s, high {np.nanmean(completion_pt['high']):.2f}s: high/low={mm_done['ratio']:.3f}, p={mm_done['pvalue']:.4g}")

    # ---- Fig2d: error likelihood per recalled item, all / low / high load ----
    hazard = {lab: click_hazard(stats_all, fn) for lab, fn in [('all', None), ('low', lambda d: d == 0), ('high', lambda d: d == 1)]}   # (hazard %, se %, n trials)
    print("Fig2d error likelihood (%): " + " | ".join(f"{lab} " + " ".join(f"{v:.1f}" for v in h) for lab, (h, _, _) in hazard.items()))

    source.add(sheet_name, 'Fig2a: success rate (%)', {'All': success_pct})
    source.add(sheet_name, 'Fig2b: success rate (%) per load', {'Low': load_pct[:, 0], 'High': load_pct[:, 1], 'p (low vs high)': [mm_success['pvalue']]})
    source.add(sheet_name, 'Fig2c: completion time (s) per load', {'Low': completion_pt['low'], 'High': completion_pt['high'], 'p (low vs high)': [mm_done['pvalue']]})
    source.add(sheet_name, 'Fig2d: error likelihood (%) per recalled item', {'Item': np.arange(1, 8), **{lab.capitalize(): h for lab, (h, _, _) in hazard.items()},
                                                                              **{f'{lab.capitalize()} SE': se for lab, (_, se, _) in hazard.items()}})


######################## Spectrogram (Fig2f) ########################
# Hippocampus, successful trials, one map per trial; t-test vs 0 per pixel, FDR (BY) at 0.01
if calc_spectrogram:
    spectro_root = {'encoding': os.path.join(final_directory, 'spectrograms'), 'retrieval': os.path.join(final_directory, 'spectrograms_retrieval')}
    for root in spectro_root.values():
        if not os.path.isdir(root):
            raise FileNotFoundError(f"{root} missing: run basic_calculations.py with calc_spectrograms = True first")

    # Successful-trial masks, from the (small) spectrum files
    trial_mask = {}
    for pid in participant_array:
        r = load_pickle('spectrum', f'{pid}_spectrum.pkl')
        for ci, ch in enumerate(r['channels']):
            trial_mask[(pid, str(ch).strip())] = np.asarray(r['select_trial_success'], dtype=bool)[:, ci]
        del r

    def extra_smooth(S, freqs, times):
        # S [n_freqs, n_times, n_units]; NaN-aware, on top of the basic_calculations smoothing:
        # 0.5 s in time, 0.5 * f**0.8 Hz in frequency (widths holding 95%)
        S = _smooth_time_gaussian(np.asarray(S, dtype=np.float32), 0.5 / (2 * 1.96) / float(np.median(np.diff(times))))
        sig_hz = np.maximum(0.5 * np.asarray(freqs, float) ** 0.8, 1e-9) / (2 * 1.96)
        W = np.exp(-0.5 * ((freqs[:, None] - freqs[None, :]) / sig_hz[:, None]) ** 2)
        fin = np.isfinite(S)
        shp = S.shape
        num = W @ np.where(fin, S, 0.0).reshape(shp[0], -1)
        den = W @ fin.reshape(shp[0], -1).astype(np.float32)
        with np.errstate(invalid='ignore', divide='ignore'):
            S = (num / den).reshape(shp).astype(np.float32)
        S[~fin] = np.nan
        return S

    # ---- Fig2f: t-map + significance per phase, cropped to the plotted window ----
    for ph, window, x_name in (('encoding', (-0.5, 6.0), 'Time from encoding onset (s)'), ('retrieval', (-1.5, 0.25), 'Time from last click (s)')):
        S, freqs, times = load_roi_spectrograms(spectro_root[ph], ph, HIPPOCAMPUS, trial_mask, elecloc_directory, participant_array)
        S = extra_smooth(S, freqs, times)
        m = (times >= window[0]) & (times <= window[1])
        t_map, sig = spectro_sig_map(S[:, m], alpha=0.01)
        print(f"Fig2f {ph}: {S.shape[-1]} trials, {sig.sum()}/{sig.size} pixels significant")
        tt, ff = np.meshgrid(times[m], freqs)                                  # long format, frequency slowest
        source.add(sheet_name, f'Fig2f: spectrogram {ph} (t-value)', {x_name: tt.ravel(), 'Frequency (Hz)': ff.ravel(),
                                                                    't-value': np.asarray(t_map, float).ravel(), 'Significant': sig.astype(int).ravel()})
        del S


######################## Bandpower (Fig2f bottom) ########################
# Hippocampal theta, successful trials, electrode average per trial, smoothed 0.75 s; t-test vs 0 at p < 0.05
if calc_bandpower:
    units = {ph: [] for ph in phases}                                          # one [n_trials, time] array per participant and phase
    bp_time, n_elec = {}, 0
    for pid in participant_array:
        r = load_pickle('bandpower', 'theta', f'{pid}_bandpower_theta.pkl')
        keep = roi_int_for(pid, r['channels'], elecloc_directory) == HIPPOCAMPUS
        n_elec += int(keep.sum())
        for ph in phases:
            bp_time.setdefault(ph, np.asarray(r[f'{ph}_time'], float))
            if not keep.any():
                continue
            raw = np.asarray(r[f'{ph}PowerSegment'][:, :, keep], dtype=np.float32)   # [n_trials, time, n_keep]
            m = np.asarray(r['select_trial_success'], bool)[:, keep]           # successful AND artifact-clean
            tr = nanmean_quiet(np.where(m[:, None, :], raw, np.nan), axis=2)
            units[ph].append(tr[np.isfinite(tr).any(axis=1)])
        del r
    print(f"\nFig2f bandpower: theta, {n_elec} hippocampal electrodes, successful trials")

    # ---- Fig2f bottom: mean +- SEM, significance vs 0, cropped to the plotted window ----
    for ph, window, x_name in (('encoding', (-0.5, 6.0), 'Time from encoding onset (s)'), ('retrieval', (-1.5, 0.25), 'Time from last click (s)')):
        t = bp_time[ph]
        w = (t >= window[0]) & (t <= window[1])
        M = stack_time({0: {0: units[ph]}}, 'trial', 0.75 * fs / (2 * 1.95))[0][0]
        if M is None:
            raise ValueError(f"No {ph} band power for the hippocampus")
        n = np.sum(np.isfinite(M), axis=0)
        _, p0 = ttest_1samp(M, 0.0, axis=0, nan_policy='omit')
        cols = {x_name: t[w], 'Success mean': nanmean_quiet(M, axis=0)[w],
                'Success SEM': (nanstd_quiet(M, axis=0) / np.sqrt(np.maximum(n, 1)))[w],
                'Success significant': (np.asarray(p0, float) < 0.05)[w].astype(int)}
        print(f"  {ph}: {M.shape[0]} trials, {cols['Success significant'].mean():.0%} of samples p < 0.05 vs 0")
        source.add(sheet_name, f'Fig2f: band power {ph} (z)', cols)


######################## Spaghetti (Fig2g; SFig1 per hemisphere) ########################
# Hippocampal power 0-3.5 s after encoding onset; LMM with random intercepts for participant and electrode
if calc_spaghetti or calc_hemi_spaghetti:
    sg_conds = {'Recalled': 'select_trial_success', 'Forgotten': 'select_trial_failure',          # condition AND artifact-clean masks
                'Low': 'select_easy_correct_trials', 'High': 'select_hard_correct_trials'}        # load: correct trials only
    sg_comparisons = {'trial success': ('Recalled', 'Forgotten'), 'trial load': ('Low', 'High')}

    def spaghetti(band, hemi=None, label='Fig2g'):
        """Panel columns per comparison {comp: cols} of one band, from hippocampal electrodes (only those of `hemi` if given)."""
        # Long table per condition: one row per (trial, electrode), power = mean over 0-3.5 s (segment is already baseline-corrected)
        rows = {c: {k: [] for k in ('participant', 'channel', 'trial', 'power')} for c in sg_conds}
        for pid in participant_array:
            r = load_pickle('bandpower', band, f'{pid}_bandpower_{band}.pkl')
            channels = np.array([str(c).strip() for c in r['channels']])
            keep = roi_int_for(pid, channels, elecloc_directory) == HIPPOCAMPUS
            if hemi is not None:
                keep &= hemisphere(pid, channels) == hemi
            if keep.any():
                t = np.asarray(r['encoding_time'], float)
                in_w = (t >= 0.0) & (t <= 3.5)
                power = nanmean_quiet(np.asarray(r['encodingPowerSegment'][:, in_w][:, :, keep], np.float32), axis=1)   # [n_trials, n_keep]
                for c, k in sg_conds.items():
                    ti, ci = np.nonzero(np.asarray(r[k], bool)[:, keep] & np.isfinite(power))
                    for key, v in (('participant', np.full(len(ti), pid)), ('channel', channels[keep][ci]), ('trial', ti), ('power', power[ti, ci])):
                        rows[c][key].append(v)
            del r
        sub = {c: {k: np.concatenate(v) for k, v in d.items()} for c, d in rows.items()}
        p_vs0 = {c: vs_zero_test(sub[c])['pvalue'] for c in sg_conds}

        # ---- one value per electrode and condition (electrodes with both conditions), p-values from the trial-level tests ----
        out = {}
        for comp, (a, b) in sg_comparisons.items():
            means = {}
            for c in (a, b):
                u = np.char.add(np.char.add(sub[c]['participant'].astype(str), '/'), sub[c]['channel'].astype(str))
                keys, inv = np.unique(u, return_inverse=True)
                means[c] = dict(zip(keys, np.bincount(inv, sub[c]['power']) / np.bincount(inv)))
            units = sorted(set(means[a]) & set(means[b]))
            p_pair = condition_test(sub[a], sub[b], (a, b))['pvalue']
            n_pt = len({k.split('/')[0] for k in units})
            print(f"{label} {band} {comp}: {len(units)} electrodes / {n_pt} participants, {a} vs 0 p={p_vs0[a]:.3g}, {b} vs 0 p={p_vs0[b]:.3g}, {a} vs {b} p={p_pair:.3g}")
            out[comp] = {a: [means[a][u] for u in units], b: [means[b][u] for u in units],
                         f'p {a} vs 0': [p_vs0[a]], f'p {b} vs 0': [p_vs0[b]], f'p {a} vs {b}': [p_pair]}
        return out

    for band in (['theta', 'hfa'] if calc_spaghetti else []):
        for comp, cols in spaghetti(band).items():
            source.add(sheet_name, f'Fig2g: {band} power (z), {comp}', cols)
    if calc_hemi_spaghetti:
        source.drop(sfig_sheet, 'SFig1 hippocampus spaghetti:')
        for band in ('theta', 'hfa'):
            for hemi in ('left', 'right'):
                for comp, cols in spaghetti(band, hemi, f'SFig1 {hemi}').items():
                    source.add(sfig_sheet, f'SFig1 hippocampus spaghetti: {band} power (z), {comp}, {hemi}', cols)


######################## Hippocampus spectrum, left vs right (SFig1) ########################
# Encoding z-spectrum, successful trials, one trial-averaged spectrum per electrode, smoothed 2 * f**0.6 Hz
if calc_hemi_spectrum:
    units, pts = {'left': [], 'right': []}, {'left': set(), 'right': set()}
    for pid in participant_array:
        r = load_pickle('spectrum', f'{pid}_spectrum.pkl')
        freqs = np.asarray(r['freqs'], float)
        channels = np.array([str(c).strip() for c in r['channels']])
        in_roi = roi_int_for(pid, channels, elecloc_directory) == HIPPOCAMPUS
        side = hemisphere(pid, channels)
        trials = np.asarray(r['select_trial_success'], bool)
        z = np.where(trials[:, None, :], np.asarray(r['encodingSpectrum_z_all'], np.float32), np.nan)   # [n_trials, n_freqs, n_ch]
        for hemi in units:
            zh = z[:, :, in_roi & (side == hemi)]
            if zh.shape[2]:
                pts[hemi].add(pid)
                units[hemi].append(nanmean_quiet(zh, axis=0).T)
        del r, z
    cols, stacks = {'Frequency (Hz)': freqs}, {}
    for hemi, U in units.items():
        M = np.vstack(U)
        M = variable_freq_gaussian(M[np.isfinite(M).any(axis=1)].T, freqs, 2.0, 0.6).T
        stacks[hemi] = M
        n = np.sum(np.isfinite(M), axis=0)
        p = np.asarray(ttest_1samp(M, 0.0, axis=0, nan_policy='omit')[1], float)
        H = hemi.capitalize()
        cols[f'{H} mean'] = nanmean_quiet(M, axis=0)
        cols[f'{H} SEM'] = nanstd_quiet(M, axis=0) / np.sqrt(np.maximum(n, 1))
        cols[f'{H} significant'] = (p < 0.05).astype(int)
        cols[f'{H} n electrodes'] = [M.shape[0]]
        cols[f'{H} n participants'] = [len(pts[hemi])]
        print(f"SFig1 {hemi} hippocampus spectrum: {M.shape[0]} electrodes / {len(pts[hemi])} participants, {cols[f'{H} significant'].mean():.0%} of frequencies p < 0.05 vs 0")
    p_lr = np.asarray(np.ma.filled(ttest_ind(stacks['left'], stacks['right'], axis=0, equal_var=False, nan_policy='omit')[1], np.nan), float)   # Welch, the two sides are different units
    cols['Left vs Right significant'] = (p_lr < 0.05).astype(int)
    print(f"SFig1 hippocampus spectrum left vs right: {cols['Left vs Right significant'].mean():.0%} of frequencies p < 0.05\n")
    source.drop(sfig_sheet, 'SFig1 hippocampus spectrum:')
    source.add(sfig_sheet, 'SFig1 hippocampus spectrum: encoding (z), left vs right', cols)


######################## All reveal paths (SFig1) ########################
if calc_paths:
    # paths that map onto each other by translation, rotation or mirroring are one path; click order is ignored, since a flip can reverse it
    transforms = [lambda t: t[:, ::-1] * [1, -1] + [0, 3],                    # rotate 90 deg clockwise on the 4x4 board
                  lambda t: t * [-1, 1] + [3, 0],                              # flip up-down
                  lambda t: t * [1, -1] + [0, 3]]                              # flip left-right
    tiles = lambda t: tuple(sorted(map(tuple, t - t.min(axis=0))))
    paths = {}                                                                 # group key -> load, success per trial, participants, trials per orientation
    for pid, st in stats_all.items():
        for path, ok, d in zip(st['reveal_paths'], st['success'], st['difficulty']):
            orbit, todo = set(), [path]
            while todo:                                                        # every shape reachable with the transforms
                q = todo.pop()
                if tiles(q) not in orbit:
                    orbit.add(tiles(q))
                    todo += [f(q) for f in transforms]
            v = paths.setdefault(min(orbit), {'load': d, 'success': [], 'pids': set(), 'shown': {}})
            v['shown'][tiles(path)] = v['shown'].get(tiles(path), 0) + 1
            v['success'].append(ok)
            v['pids'].add(pid)
    cols = {}
    for lab, d in (('Low', 0), ('High', 1)):
        g = sorted((v for v in paths.values() if v['load'] == d), key=lambda v: (-np.mean(v['success']), -len(v['success'])))   # by % correct, then trials
        ok = np.concatenate([v['success'] for v in g])
        pps = set().union(*[v['pids'] for v in g])
        cols[f'{lab} path (row,col tiles)'] = [';'.join(f'{r},{c}' for r, c in max(v['shown'], key=v['shown'].get)) for v in g]   # most common orientation is drawn
        cols[f'{lab} correct (%)'] = [100 * np.mean(v['success']) for v in g]
        cols[f'{lab} trials'] = [len(v['success']) for v in g]
        cols[f'{lab} participants'] = [len(v['pids']) for v in g]
        cols[f'{lab} load correct (%)'] = [100 * ok.mean()]
        cols[f'{lab} load trials'] = [len(ok)]
        cols[f'{lab} load participants'] = [len(pps)]
        print(f"SFig1 paths {lab.lower()} load: {len(g)} unique paths, {100 * ok.mean():.1f}% correct over {len(ok)} trials, {len(pps)} participants")
    source.drop(sfig_sheet, 'SFig1 paths:')
    source.add(sfig_sheet, 'SFig1 paths: all unique reveal paths by load, pooled over translation, rotation, mirror x, mirror y', cols)


######## Save ########
if calc_behavior or calc_spectrogram or calc_bandpower or calc_spaghetti or calc_paths or calc_hemi_spectrum or calc_hemi_spaghetti:
    source.save()
