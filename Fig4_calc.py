"""
Plotting values for Fig 4 (Fig4 sheet) and the pair coverage of Supplementary Fig 1 (SFig1 sheet),
written to Data/Saved_values/Source_data.xlsx. Run Preprocessing/basic_calculations.py first.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')                                             # one BLAS thread, set before numpy loads: the many small mixed-model fits run ~45x faster
import gc
import time
import numpy as np
from scipy.signal import decimate, detrend, butter, sosfiltfilt, hilbert
from scipy.signal.windows import dpss
from scipy.stats import vonmises
from scipy.ndimage import gaussian_filter1d
from functions import roi_int_for, load_timedomain, condition_mask, lme_wald, SourceData, band_gc_shuffled


########## Parts ##########
calc_pairs        = True            # True | False  (SFig1)
calc_icoh         = False           # True | False  (Fig4b)
calc_spec         = False           # True | False  (Fig4c)
calc_tc           = False           # True | False  (Fig4c lower: band over time, low vs high load)
calc_gc           = False           # True | False  (Fig4d, Fig4e: spectral Granger + delay)
########## Data ###########
code_dir          = os.path.dirname(os.path.abspath(__file__))
data_dir          = os.path.join(os.path.dirname(code_dir), 'Data')
elecloc_directory = os.path.join(data_dir, 'Electrode_locations')
final_directory   = os.path.join(data_dir, 'Saved_values')
participant_array = [f'P{i:02d}' for i in range(1, 15)]                      # P01 - P14
###########################
source = SourceData(os.path.join(final_directory, 'Source_data.xlsx'))
sheet_name, pairs_sheet = 'Fig4', 'SFig1'
timedomain_dir = os.path.join(final_directory, 'timedomain')
roi_names = {0: 'Rest', 1: 'Hippocampus', 2: 'ACC', 3: 'dmPFC', 4: 'dlPFC', 5: 'SMA'}
use_rois = [1, 2, 3, 4]                                                        # one matrix row / column each
labels = [roi_names[r] for r in use_rois]
n_roi = len(use_rois)
cells = [(i, j) for i in range(n_roi) for j in range(i)]                       # lower triangle without the diagonal, row ROI i, column ROI j
shaft = lambda nm: ''.join(c for c in str(nm) if not c.isdigit())
stars = lambda q: '  ***' if q < 0.001 else '  **' if q < 0.01 else '  *' if q < 0.05 else ''
t_start = time.time()
any_part = calc_pairs or calc_icoh or calc_spec or calc_tc or calc_gc
cut_txt = 'theta power vs baseline p < 0.05 (uncorrected) in encoding or retrieval for ACC, dmPFC, dlPFC, all electrodes elsewhere'


def cell_pairs(by_roi, channels):
    """Every (cell, a, b) pair of electrode indices, by ROI cell, same-shaft pairs dropped."""
    out, n_drop = [], 0
    for i, j in cells:
        prs = [(a, b) for a in by_roi[i] for b in by_roi[j]]
        n0 = len(prs)
        prs = [(a, b) for a, b in prs if shaft(channels[a]) != shaft(channels[b])]
        n_drop += n0 - len(prs)
        out += [((i, j), a, b) for a, b in prs]
    return out, n_drop


def window_transforms(S, need, starts, nps, n_tapers, nw, fk):
    """Multitaper FFT of every channel in `need`, per trial and sliding window: [n_trials, n_win, n_tapers, n_f]."""
    tapers = dpss(nps, nw, Kmax=n_tapers)
    nfft = 2 * nps                                                             # zero-padding factor 2
    F = {}
    for c in need:
        seg = np.stack([S[c][:, s:s + nps] for s in starts], axis=1)
        seg = seg - seg.mean(axis=-1, keepdims=True)
        out = np.empty((seg.shape[0], len(starts), n_tapers, int(fk.sum())), np.complex64)
        for k in range(n_tapers):
            out[:, :, k, :] = np.fft.rfft(seg * tapers[k], n=nfft, axis=-1)[..., fk]
        F[c] = out
    return F


def jackknife_ic(X, Y):
    """Jackknife pseudo-values of the imaginary coherence per trial: [N, n_win, n_f]."""
    N = len(X)
    Sxy, Pxx, Pyy = (X * np.conj(Y)).sum(axis=2), (np.abs(X) ** 2).sum(axis=2), (np.abs(Y) ** 2).sum(axis=2)
    Txy, Txx, Tyy = Sxy.sum(axis=0), Pxx.sum(axis=0), Pyy.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return N * np.abs(Txy.imag) / np.sqrt(Txx * Tyy) - (N - 1) * np.abs((Txy - Sxy).imag) / np.sqrt((Txx - Pxx) * (Tyy - Pyy))


def jt(da):
    """t over trials of the pseudo-values minus their baseline."""
    return da.mean(axis=0) / (da.std(axis=0, ddof=1) / np.sqrt(len(da)))


######################## Shared settings of the parts ########################
# Fig4b: encoding, successful trials, 1 s multitaper windows every 0.1 s (NW 2, 3 tapers) at 512 Hz, ERP removed;
# jackknife t vs the window centred at -0.5 s, delta 1-4 Hz and theta 4-8 Hz tested separately per ROI cell (LMM)
nw_windows = {'Early encoding': (0.0, 2.0), 'Late encoding': (2.0, 4.0), 'Recall': (4.0, 6.0)}   # s, by window centre
nw_multi   = {'δ': (1, 4), 'θ': (4, 8)}
nw_random  = ('participant', 'elec_a', 'elec_b')
# Fig4c: ACC-dmPFC pairs, encoding, 1 s windows every 0.1 s (NW 2, 3 tapers) at 512 Hz up to 30 Hz
sp_rois = (2, 3)
sp_name = '-'.join(roi_names[r] for r in sp_rois)
sp_random = ('elec_a', 'elec_b')
# Fig4d, Fig4e: band spectral Granger (VAR order 30 at 64 Hz) and phase delay over one interval, successful trials
gc_panels = {'Fig4d': {'rois': (2, 3), 'band': (4, 8), 'window': (2.0, 4.0), 'condition': 'success'},
             'Fig4e': {'rois': (1, 3), 'band': (1, 4), 'window': (2.0, 4.0), 'condition': 'success'}}
gc_fs, gc_order, gc_n_perm, gc_random = 64, 30, 100, ('elec_a', 'elec_b')
gc_orders_extra = [40, 50]                                                     # VAR orders rerun forward only (SFig1)

r_sp, sp_pt, sp_cha, sp_chb, sp_ntr = [], [], [], [], []                     # per pair: jackknife t map [n_win, n_f], ids, trials
sp_times = None
tc_conds = ('low', 'high')
tc_A, tc_S, tc_ntr = ({c: [] for c in tc_conds} for _ in range(3))           # per condition, per pair: theta imaginary coherence [n_win], its chance floor, trials
tc_pt, tc_cha, tc_chb = [], [], []
rng_tc = np.random.default_rng(0)
lo_s, hi_s = -1.0, 6.5                                                         # Fig4b sweep: baseline and every interval, plus half a window

pair_counts, pair_subjects = np.zeros((n_roi, n_roi), int), np.zeros((n_roi, n_roi), int)
an_counts, an_elecs, an_subjects = (np.zeros((n_roi, n_roi), int) for _ in range(3))   # analysed pairs (Fig4b), distinct electrodes in them, participants
n_shaft_tot = 0
r_cell, r_pt, r_cha, r_chb, r_ntr, r_tc, r_tb = [], [], [], [], [], [], []   # per pair: cell, ids, trials, t over time [n_win] and per band [n_win, n_bands]
nw_times = None
if calc_gc:
    gc_freqs = np.arange(0.0, gc_fs / 2 + 0.125, 0.25)                         # 0.25 Hz grid
    gc_fb = {k: (gc_freqs >= c['band'][0]) & (gc_freqs <= c['band'][1]) for k, c in gc_panels.items()}
    gc_wlen = {k: int(round((c['window'][1] - c['window'][0]) * gc_fs)) for k, c in gc_panels.items()}
    gc_rng = {k: np.random.default_rng(0) for k in gc_panels}                  # one stream per panel, so a panel's floor does not depend on the others
    gc_rng_rev = {k: np.random.default_rng(1) for k in gc_panels}              # reversed data: own stream
    gc_rng_ord = {k: {o: np.random.default_rng(0) for o in gc_orders_extra} for k in gc_panels}   # same shuffles as the main order, so orders differ only in the model
    gc_res = {k: {f: [] for f in ('obs', 'floor', 'p', 'pt', 'cha', 'chb', 'ntr', 'dl', 'obs_r', 'floor_r') + tuple(f'{f}_o{o}' for o in gc_orders_extra for f in ('obs', 'floor', 'p'))} for k in gc_panels}
    for k, c in gc_panels.items():
        n_el = (c['band'][1] - c['band'][0]) / (gc_fs / gc_order)
        print(f"{k}: VAR order {gc_order} @ {gc_fs} Hz = {1000 * gc_order / gc_fs:.0f} ms history, resolution {gc_fs / gc_order:.2f} Hz -> {c['band'][0]:g}-{c['band'][1]:g} Hz spans {n_el:.1f} elements" + ('' if n_el >= 2 else '  <- band not separable from its neighbours'))


######################## Shared: one pass over the participants ########################
for pid in participant_array if any_part else []:
    d = load_timedomain(pid, timedomain_dir, with_segments=calc_icoh or calc_spec or calc_tc or calc_gc)
    d.pop('retrieval_segment', None)                                           # no part uses the retrieval phase
    channels = np.array([str(c).strip() for c in d['channels']])
    roi = roi_int_for(pid, channels, elecloc_directory)
    clean = d['trial_keep_masks'].sum(axis=0) >= 5
    usable = clean & np.isin(roi, use_rois)

    # ---- SFig1: every simultaneously recorded pair of usable electrodes, per ROI cell ----
    all_pairs, n_shaft = cell_pairs([np.where(usable & (roi == r))[0] for r in use_rois], channels)
    n_shaft_tot += n_shaft
    m = np.zeros((n_roi, n_roi), int)
    for (i, j), _, _ in all_pairs:
        m[i, j] += 1
    pair_counts += m
    pair_subjects += (m > 0).astype(int)
    line = f"  {pid}: {len(channels):3d} channels, {len(d['trial_success']):3d} trials -> {int(usable.sum()):3d} usable in the ROIs, {len(all_pairs):4d} pairs"

    # ---- electrode cut ----
    sig = {ph: np.nan_to_num(np.asarray(d[f'pvalue_{ph}'], float), nan=1.0) < 0.05 for ph in ('encoding', 'retrieval')}
    ok_all = clean & ((sig['encoding'] | sig['retrieval']) | ~np.isin(roi, [2, 3, 4]))
    ok = ok_all & np.isin(roi, use_rois)
    km = d['trial_keep_masks']
    success = condition_mask(d['trial_success'], d['trial_difficulty'], 'success')

    # ---- SFig1: analysed pairs, the cut electrodes with at least 5 clean successful trials, as Fig4b ----
    if calc_pairs:
        m = np.zeros((n_roi, n_roi), int)
        el = {}                                                                # cell -> electrodes in at least one of its analysed pairs
        for (i, j), a, b in cell_pairs([np.where(ok & (roi == r))[0] for r in use_rois], channels)[0]:
            if (km[:, a] & km[:, b] & success).sum() >= 5:
                m[i, j] += 1
                el.setdefault((i, j), set()).update((a, b))
        an_counts += m
        for (i, j), e in el.items():
            an_elecs[i, j] += len(e)
        an_subjects += (m > 0).astype(int)
        line += f" | analysed {int(m.sum())} pairs"

    # ---- Fig4c: imaginary coherence spectrogram (and its theta band over time) for every ACC-dmPFC pair ----
    if calc_spec or calc_tc:
        ea, eb = (np.where(ok_all & (roi == r))[0] for r in sp_rois)
        sp_pairs = [(a, b) for a in ea for b in eb if a != b and shaft(channels[a]) != shaft(channels[b])]
        line += f" | {sp_name}: {len(ea)} x {len(eb)} -> {len(sp_pairs)} pairs"
        if sp_pairs:
            fs = d['fs']
            q = max(1, int(round(fs / 512)))
            fs_eff = fs / q
            need = sorted({c for ab in sp_pairs for c in ab})
            S = {c: detrend(decimate(d['encoding_segment'][c].astype(np.float64), q, axis=-1, ftype='fir', zero_phase=True) if q > 1
                            else d['encoding_segment'][c].astype(np.float64), axis=-1, type='linear') for c in need}   # the whole saved segment
            T = S[need[0]].shape[1]
            nps = int(round(1.0 * fs_eff))
            starts = np.arange(0, T - nps + 1, max(1, int(round(0.1 * fs_eff))))
            centres = d['encoding_time'][::q][:T][starts + nps // 2]
            fa = np.fft.rfftfreq(2 * nps, 1.0 / fs_eff)
            fk = (fa > 0) & (fa <= 30)                                         # no 0 Hz: its imaginary part is always 0, a NaN t that smoothing would spread
            if sp_times is None:
                sp_times, sp_freqs = centres, fa[fk]
                bm = (sp_times >= -1.0 - 1e-6) & (sp_times <= -0.25 + 1e-6)    # spectrogram baseline, by window centre
                tbm = (sp_times >= -0.5 - 1e-6) & (sp_times <= 0.0 + 1e-6)    # Fig4c lower baseline, by window centre
            elif len(centres) != len(sp_times):
                raise ValueError(f"{pid} yields {len(centres)} windows, expected {len(sp_times)}")
            F = window_transforms(S, need, starts, nps, 3, 2.0, fk)
            del S
            flat = lambda A: A.transpose(1, 0, 2, 3).reshape(A.shape[1], -1, A.shape[3])   # trials and tapers are both observations of a window
            for a, b in (sp_pairs if calc_spec else []):                       # successful trials, jackknife t vs the baseline per bin
                keep = km[:, a] & km[:, b] & success
                if keep.sum() < 5:
                    continue
                X, Y = F[a][keep], F[b][keep]
                X, Y = X - X.mean(axis=0, keepdims=True), Y - Y.mean(axis=0, keepdims=True)   # ERP removed
                ps = jackknife_ic(X, Y)
                with np.errstate(invalid='ignore', divide='ignore'):
                    r_sp.append(jt(ps - ps[:, bm].mean(axis=1, keepdims=True)).astype(np.float32))
                sp_pt.append(pid), sp_ntr.append(int(keep.sum())), sp_cha.append(f'{pid}/{channels[a]}'), sp_chb.append(f'{pid}/{channels[b]}')
            if calc_tc:                                                        # 4-8 Hz imaginary coherence per load, all trials; a pair needs 5 clean trials in each load
                fb = (fa[fk] >= 4 - 1e-6) & (fa[fk] <= 8 + 1e-6)
                cm = {c: condition_mask(d['trial_success'], d['trial_difficulty'], c) for c in tc_conds}
                icb = lambda Xr, Yr, den: (np.abs((Xr * np.conj(Yr)).mean(axis=1).imag) / den).mean(axis=1)
                for a, b in sp_pairs:
                    both = km[:, a] & km[:, b]
                    if min(int((both & cm[c]).sum()) for c in tc_conds) < 5:
                        continue
                    for c in tc_conds:
                        X, Y = F[a][both & cm[c]][..., fb], F[b][both & cm[c]][..., fb]
                        X, Y = X - X.mean(axis=0, keepdims=True), Y - Y.mean(axis=0, keepdims=True)
                        Xr, Yr = flat(X), flat(Y)
                        den = np.sqrt((np.abs(Xr) ** 2).mean(axis=1) * (np.abs(Yr) ** 2).mean(axis=1))
                        tc_A[c].append(icb(Xr, Yr, den).astype(np.float32))
                        fl = sum(icb(Xr, flat(np.roll(Y, rng_tc.integers(1, len(Y)), axis=0)), den) for _ in range(2))   # chance floor: 2 trial-shuffle surrogates
                        tc_S[c].append((fl / 2 * np.ones(len(starts))).astype(np.float32))
                        tc_ntr[c].append(int((both & cm[c]).sum()))
                    tc_pt.append(pid), tc_cha.append(f'{pid}/{channels[a]}'), tc_chb.append(f'{pid}/{channels[b]}')
                line += f" | 4-8 Hz low/high: {sum(p_ == pid for p_ in tc_pt)} pairs"
            del F

    # ---- Fig4b: imaginary coherence over time for the pairs of the cut electrodes ----
    if calc_icoh:
        pairs, _ = cell_pairs([np.where(ok & (roi == r))[0] for r in use_rois], channels)
        line += f" | cut: " + ' '.join(f"{labels[k]} {int((ok & (roi == r)).sum())}" for k, r in enumerate(use_rois)) + f" -> {len(pairs)} pairs"
        if pairs:
            fs = d['fs']
            tax = d['encoding_time']
            if tax[0] > lo_s + 1 / fs or tax[-1] < hi_s - 2 / fs:
                raise ValueError(f"the sweep needs {lo_s:.2f} to {hi_s:.2f} s but the saved encoding segment runs {tax[0]:.2f} to {tax[-1]:.2f} s")
            w = (tax >= lo_s) & (tax < hi_s)
            q = max(1, int(round(fs / 512)))
            fs_eff = fs / q
            need = sorted({c for _, a, b in pairs for c in (a, b)})
            S = {}
            for c in need:
                s_ = d['encoding_segment'][c][:, w].astype(np.float64)
                S[c] = detrend(decimate(s_, q, axis=-1, ftype='fir', zero_phase=True) if q > 1 else s_, axis=-1, type='linear')
            T = S[need[0]].shape[1]
            nps = int(round(1.0 * fs_eff))
            starts = np.arange(0, T - nps + 1, max(1, int(round(0.1 * fs_eff))))
            centres = tax[w][::q][:T][starts + nps // 2]
            fa = np.fft.rfftfreq(2 * nps, 1.0 / fs_eff)
            fk = (fa >= 1) & (fa <= 8)
            if nw_times is None:
                nw_times, nw_freqs = centres, fa[fk]
                f_bands = list(nw_multi.values())
                bmask = np.array([(nw_freqs >= lo - 1e-6) & (nw_freqs <= hi + 1e-6) for lo, hi in f_bands], float)
                bmask /= bmask.sum(axis=1, keepdims=True)                      # rows average their bins
                base_m = np.zeros(len(nw_times), bool)
                base_m[int(np.argmin(np.abs(nw_times + 0.5)))] = True          # baseline: the window centred at -0.5 s
            elif len(centres) != len(nw_times):
                raise ValueError(f"{pid} yields {len(centres)} windows, expected {len(nw_times)}")
            F = window_transforms(S, need, starts, nps, 3, 2.0, fk)            # one transform per channel, reused by every pair that contains it
            del S

            # jackknife over trials: leave-one-out imaginary coherence -> pseudo-values, each trial paired with its own baseline, t at every window centre
            with np.errstate(invalid='ignore', divide='ignore'):
                for cell, a, b in pairs:
                    keep = km[:, a] & km[:, b] & success
                    if keep.sum() < 5:
                        continue
                    X, Y = F[a][keep], F[b][keep]
                    X, Y = X - X.mean(axis=0, keepdims=True), Y - Y.mean(axis=0, keepdims=True)
                    N = len(X)
                    Sxy, Pxx, Pyy = (X * np.conj(Y)).sum(axis=2), (np.abs(X) ** 2).sum(axis=2), (np.abs(Y) ** 2).sum(axis=2)
                    Txy, Txx, Tyy = Sxy.sum(axis=0), Pxx.sum(axis=0), Pyy.sum(axis=0)
                    th_all_f = np.abs(Txy.imag) / np.sqrt(Txx * Tyy)                                   # [n_win, n_f]
                    th_loo_f = np.abs((Txy - Sxy).imag) / np.sqrt((Txx - Pxx) * (Tyy - Pyy))           # [N, n_win, n_f]
                    ps = N * th_all_f.mean(axis=-1) - (N - 1) * th_loo_f.mean(axis=-1)                # [N, n_win]
                    r_tc.append(jt(ps - ps[:, base_m].mean(axis=1, keepdims=True)))
                    psb = N * (th_all_f @ bmask.T) - (N - 1) * (th_loo_f @ bmask.T)                   # [N, n_win, n_bands]
                    r_tb.append(jt(psb - psb[:, base_m].mean(axis=1, keepdims=True)))
                    r_cell.append(cell), r_pt.append(pid), r_ntr.append(N), r_cha.append(f'{pid}/{channels[a]}'), r_chb.append(f'{pid}/{channels[b]}')
            del F

    # ---- Fig4d, Fig4e: band spectral Granger per pair over one interval, observed and against trial shuffles of B ----
    if calc_gc:
        fs = d['fs']
        q = max(1, int(round(fs / gc_fs)))
        tax_g = d['encoding_time'][::q]
        dec = {}                                                               # whole segment decimated once per channel, then cut, so filter edges stay outside the interval
        for key, cfg in gc_panels.items():
            ga, gb = cfg['rois']
            ea, eb = (np.where(ok_all & (roi == r))[0] for r in (ga, gb))
            prs = [(a, b) for a in ea for b in eb if a != b and shaft(channels[a]) != shaft(channels[b])]
            if not prs:
                continue
            for c in {c for pr in prs for c in pr} - set(dec):
                s_ = d['encoding_segment'][c].astype(np.float64)
                dec[c] = decimate(s_, q, axis=-1, ftype='fir', zero_phase=True) if q > 1 else s_
            tg = tax_g[:dec[prs[0][0]].shape[1]]
            s0 = int(np.searchsorted(tg, cfg['window'][0] - 1e-9))
            if s0 + gc_wlen[key] > len(tg) or tg[0] > cfg['window'][0] + 1 / gc_fs:
                raise ValueError(f"{pid}: the encoding segment runs {tg[0]:.2f} to {tg[-1]:.2f} s, not covering {cfg['window']}")
            cm = condition_mask(d['trial_success'], d['trial_difficulty'], cfg['condition'])
            n0 = len(gc_res[key]['pt'])
            # delay: band-passed analytic signal at 128 Hz over the whole segment, cut to the window afterwards so the filter edges stay outside it
            q2 = max(1, int(round(fs / 128)))
            sos = butter(4, cfg['band'], btype='bandpass', fs=fs / q2, output='sos')
            Zd = {}
            for c in {c for pr in prs for c in pr}:
                s_ = d['encoding_segment'][c].astype(np.float64)
                Zd[c] = hilbert(sosfiltfilt(sos, decimate(s_, q2, axis=-1, ftype='fir', zero_phase=True) if q2 > 1 else s_, axis=-1), axis=-1)
            td = d['encoding_time'][::q2][:next(iter(Zd.values())).shape[1]]
            wd = (td >= cfg['window'][0] - 1e-9) & (td < cfg['window'][1])
            Zd = {c: z[:, wd] for c, z in Zd.items()}
            for a, b in prs:
                keep = km[:, a] & km[:, b] & cm
                if keep.sum() < 5:
                    continue
                X = np.stack([detrend(dec[c][keep, s0:s0 + gc_wlen[key]], axis=-1, type='linear') for c in (a, b)], axis=1)   # [n_trials, 2, T]: 0 = A, 1 = B
                X = X - X.mean(axis=0, keepdims=True)                          # ERP removed
                X = X / X.std(axis=-1, keepdims=True)
                obs = band_gc_shuffled(X, gc_order, [np.arange(len(X))], gc_freqs, gc_fs, gc_fb[key])[0]
                sur = band_gc_shuffled(X, gc_order, [gc_rng[key].permutation(len(X)) for _ in range(gc_n_perm)], gc_freqs, gc_fs, gc_fb[key])
                n_ok = np.isfinite(sur).sum(axis=0)
                r_ = gc_res[key]
                r_['obs'].append(obs), r_['floor'].append(np.nanmean(sur, axis=0)), r_['p'].append((np.nansum(sur >= obs, axis=0) + 1) / (n_ok + 1))
                # same trials run backwards in time: a true lead flips its net direction, volume conduction or shared noise does not
                Xr = np.ascontiguousarray(X[..., ::-1])
                r_['obs_r'].append(band_gc_shuffled(Xr, gc_order, [np.arange(len(Xr))], gc_freqs, gc_fs, gc_fb[key])[0])
                r_['floor_r'].append(np.nanmean(band_gc_shuffled(Xr, gc_order, [gc_rng_rev[key].permutation(len(Xr)) for _ in range(gc_n_perm)], gc_freqs, gc_fs, gc_fb[key]), axis=0))
                for o in gc_orders_extra:                                      # same pair at another VAR order, forward only
                    obs_o = band_gc_shuffled(X, o, [np.arange(len(X))], gc_freqs, gc_fs, gc_fb[key])[0]
                    sur_o = band_gc_shuffled(X, o, [gc_rng_ord[key][o].permutation(len(X)) for _ in range(gc_n_perm)], gc_freqs, gc_fs, gc_fb[key])
                    r_[f'obs_o{o}'].append(obs_o), r_[f'floor_o{o}'].append(np.nanmean(sur_o, axis=0)), r_[f'p_o{o}'].append((np.nansum(sur_o >= obs_o, axis=0) + 1) / (np.isfinite(sur_o).sum(axis=0) + 1))
                za, zb = Zd[a][keep], Zd[b][keep]
                za, zb = za - za.mean(axis=0, keepdims=True), zb - zb.mean(axis=0, keepdims=True)
                r_['dl'].append(np.mean(np.exp(1j * (np.angle(za) - np.angle(zb)))))   # + = A's phase ahead, |v| = PLV
                r_['pt'].append(pid), r_['cha'].append(f'{pid}/{channels[a]}'), r_['chb'].append(f'{pid}/{channels[b]}'), r_['ntr'].append(int(keep.sum()))
            line += f" | {key} {roi_names[ga]}-{roi_names[gb]}: {len(gc_res[key]['pt']) - n0} pairs"
        del dec
    print(line + f"  [{time.time() - t_start:.0f} s]")
    del d
    gc.collect()


######################## SFig1: simultaneously recorded pairs ########################
if calc_pairs:
    shown = np.zeros((n_roi, n_roi), bool)
    for i, j in cells:
        shown[i, j] = True
    print(f"\nSFig1: simultaneously recorded electrode pairs, {len(participant_array)} participants, no within-ROI pairs, "
          f"{n_shaft_tot} same-shaft pairs dropped, {int(pair_counts[shown].sum())} pairs total")
    print(f"  {'pairs / participants':24s}" + ''.join(f"{l:>16s}" for l in labels))
    for i in range(n_roi):
        print(f"  {labels[i]:24s}" + ''.join(f"{f'{pair_counts[i, j]} / {pair_subjects[i, j]}':>16s}" if shown[i, j] else f"{'':>16s}" for j in range(n_roi)))
    print()
    print(f"  analysed (electrode cut: {cut_txt}; >= 5 clean success trials per pair), {int(an_counts[shown].sum())} pairs total")
    print(f"  {'pairs / electrodes / pts':24s}" + ''.join(f"{l:>18s}" for l in labels))
    for i in range(n_roi):
        print(f"  {labels[i]:24s}" + ''.join(f"{f'{an_counts[i, j]} / {an_elecs[i, j]} / {an_subjects[i, j]}':>18s}" if shown[i, j] else f"{'':>18s}" for j in range(n_roi)))
    print()
    source.drop(pairs_sheet, 'SFig1: simultaneously recorded')
    source.drop(pairs_sheet, 'SFig1: analysed')
    for title, mat in (('electrode pairs', an_counts), ('electrodes in the pairs', an_elecs), ('participants with at least one pair', an_subjects)):
        cols = {'Region': labels}
        for j in range(n_roi):
            cols[labels[j]] = [float(mat[i, j]) if shown[i, j] else np.nan for i in range(n_roi)]   # lower triangle; untested cells empty
        source.add(pairs_sheet, f'SFig1: analysed {title}', cols)


######################## Fig4b: imaginary coherence per interval ########################
if calc_icoh:
    if not r_tc:
        raise RuntimeError("no pair had at least 5 clean successful trials")
    pr_cell, pr_pt, pr_cha, pr_chb = np.array(r_cell), np.array(r_pt), np.array(r_cha), np.array(r_chb)
    pr_tc, pr_tb = np.array(r_tc), np.array(r_tb)                            # [n_pairs, n_win], [n_pairs, n_win, n_bands]
    mb_names = list(nw_multi)
    band_txt = ', '.join(f'{nm} {lo:g}-{hi:g} Hz' for nm, (lo, hi) in nw_multi.items())
    print(f"Fig4b: imaginary coherence, electrode cut ({cut_txt}), {len(pr_tc)} pairs over {len(set(r_pt))} participants, same-shaft pairs dropped")
    print(f"  {len(nw_times)} windows of 1s every 0.1s, centres {nw_times[0]:+.2f} to {nw_times[-1]:+.2f} s | 3 tapers, NW=2 -> +-2.00 Hz | {len(nw_freqs)} frequencies {nw_freqs[0]:.1f}-{nw_freqs[-1]:.1f} Hz")
    print(f"  baseline: window centred {nw_times[base_m][0]:+.2f} s | encoding [success], t vs baseline | LMM random intercepts for {', '.join(nw_random)}, uncorrected")

    for k_win, (win_name, win) in enumerate(nw_windows.items()):
        wm = (nw_times >= win[0] - 1e-6) & (nw_times <= win[1] + 1e-6)
        val, bandval = pr_tc[:, wm].mean(axis=1), pr_tb[:, wm].mean(axis=1)   # jackknife t averaged over the interval: [n_pairs], [n_pairs, n_bands]
        print(f"\n{win_name} {win[0]:g}-{win[1]:g} s: {int(wm.sum())} windows centred {nw_times[wm][0]:+.2f} to {nw_times[wm][-1]:+.2f} s")

        # ---- one mixed model per ROI cell over its pairs, every band separately ----
        npairs, npt = np.zeros((n_roi, n_roi), int), np.zeros((n_roi, n_roi), int)
        mb_est, mb_p = (np.full((n_roi, n_roi, len(nw_multi)), np.nan) for _ in range(2))
        for i, j in cells:
            k = (pr_cell[:, 0] == i) & (pr_cell[:, 1] == j) & np.isfinite(val)
            npairs[i, j], npt[i, j] = int(k.sum()), len(set(pr_pt[k]))
            k = (pr_cell[:, 0] == i) & (pr_cell[:, 1] == j) & np.isfinite(bandval).all(axis=1)
            if k.sum() < 3 or len(set(pr_pt[k])) < 2:
                continue
            try:
                r = lme_wald(bandval[k], pr_pt[k], pr_cha[k], pr_chb[k], random=nw_random, verbose=False)
                mb_est[i, j], mb_p[i, j] = r['est'], r['p_z']
            except Exception as e:
                print(f"  {labels[i]} - {labels[j]}: the mixed model failed ({e})")

        # ---- the value drawn per cell: the band with the smallest p ----
        bi = np.argmin(np.where(np.isfinite(mb_p), mb_p, 2.0), axis=2)[..., None]
        E, Q = np.take_along_axis(mb_est, bi, 2)[..., 0], np.take_along_axis(mb_p, bi, 2)[..., 0]
        print(f"  uncorrected, {int(np.isfinite(mb_p).sum())} tests:")
        for i, j in cells:
            if np.isfinite(mb_est[i, j]).any():
                print(f"  {labels[i]:>12} - {labels[j]:<12} {npairs[i, j]:5d} pairs / {npt[i, j]:2d} pts   " + '   '.join(f"{nm} t = {mb_est[i, j, b]:+.3f} p = {mb_p[i, j, b]:.3g}{stars(mb_p[i, j, b])}" for b, nm in enumerate(mb_names)))

        rc = [(i, j) for i, j in cells if np.isfinite(E[i, j])]
        cols = {'Region A': [labels[i] for i, j in rc], 'Region B': [labels[j] for i, j in rc],
                'Value drawn (t)': [E[i, j] for i, j in rc], 'p drawn': [Q[i, j] for i, j in rc], 'Significant': [int(Q[i, j] < 0.05) for i, j in rc]}
        cols['Band drawn'] = [mb_names[int(bi[i, j, 0])] for i, j in rc]
        for b, nm in enumerate(mb_names):
            cols[f'{nm} {nw_multi[nm][0]:g}-{nw_multi[nm][1]:g} Hz estimate'] = [mb_est[i, j, b] for i, j in rc]
            cols[f'{nm} {nw_multi[nm][0]:g}-{nw_multi[nm][1]:g} Hz q'] = [mb_p[i, j, b] for i, j in rc]
        cols['Pairs'] = [npairs[i, j] for i, j in rc]
        cols['Participants'] = [npt[i, j] for i, j in rc]
        source.add(sheet_name, f'Fig4b{k_win + 1}: imaginary coherence, {win_name.lower()} {win[0]:g}-{win[1]:g}s, {band_txt}', cols)
    print(f"\n[{time.time() - t_start:.0f} s]")


######################## Fig4c: imaginary coherence spectrogram ########################
# Jackknife t vs baseline per pair, smoothed 0.6 Hz / 0.15 s (sigma); LMM per bin over the pairs, random intercepts for both electrodes, p < 0.05
if calc_spec:
    if not r_sp:
        raise RuntimeError(f"no {sp_name} pair had at least 5 clean trials")
    A = np.array(r_sp)                                                         # [n_pairs, n_win, n_f]
    sp_pt, sp_cha, sp_chb, sp_ntr = np.array(sp_pt), np.array(sp_cha), np.array(sp_chb), np.array(sp_ntr)
    A = gaussian_filter1d(A, 0.15 / (sp_times[1] - sp_times[0]), axis=1, mode='nearest')
    A = gaussian_filter1d(A, 0.6 / (sp_freqs[1] - sp_freqs[0]), axis=2, mode='nearest')
    tx = (sp_times >= -0.5 - 1e-6) & (sp_times <= 6.0 + 1e-6)
    fy = (sp_freqs >= 1 - 1e-6) & (sp_freqs <= 12 + 1e-6)
    Pd = A[:, tx][:, :, fy]                                                    # [n_pairs, n_t, n_f] the bins shown and tested
    Z = Pd.mean(axis=0)                                                        # [n_t, n_f]

    print(f"Fig4c: mixed model per bin, {len(Pd)} pairs x {Pd.shape[1] * Pd.shape[2]} bins ...")
    pv = lme_wald(Pd.reshape(len(Pd), -1), sp_pt, sp_cha, sp_chb, random=sp_random, verbose=False)['p_z'].reshape(Pd.shape[1:])
    sig_map = np.nan_to_num(pv, nan=1.0) < 0.05

    print(f"\nFig4c: {sp_name} imaginary coherence, encoding [success], {len(A)} pairs over {len(set(sp_pt))} participants, {sp_ntr.min()}-{sp_ntr.max()} trials per pair")
    print(f"  {len(sp_times)} windows of 1s every 0.1s | 3 tapers, NW=2 -> +-2.00 Hz on a {sp_freqs[1] - sp_freqs[0]:.2f} Hz grid | smoothed sigma 0.6 Hz / 0.15 s")
    print(f"  baseline: {int(bm.sum())} windows centred {sp_times[bm][0]:+.2f} to {sp_times[bm][-1]:+.2f} s | t vs baseline")
    print(f"  significance: mixed model over {len(Pd)} pairs, uncorrected, alpha 0.05 -> {int(sig_map.sum())}/{sig_map.size} bins ({100 * sig_map.mean():.0f}%) inside -0.5-6 s, 1-12 Hz")
    pk = np.unravel_index(np.nanargmax(Z), Z.shape)
    print(f"  peak {Z[pk]:+.3f} at {sp_times[tx][pk[0]]:.2f} s, {sp_freqs[fy][pk[1]]:.1f} Hz\n")

    # written long: one row per bin, frequency slowest, as the plot folds it back
    tt, ff = np.meshgrid(sp_times[tx], sp_freqs[fy])
    source.drop(sheet_name, 'Fig4c:')
    source.add(sheet_name, f'Fig4c: {sp_name} imaginary coherence spectrogram (t)', {
        'Time (s)': tt.ravel(), 'Frequency (Hz)': ff.ravel(), 'Imaginary coherence (t)': Z.T.ravel(), 'Significant': sig_map.T.astype(int).ravel()})


######################## Fig4c lower: theta imaginary coherence over time, low vs high load ########################
# Per load: excess over the chance floor, minus its -0.5-0 s mean, in units of its -0.5-0 s SD (z);
# every 5th window centre tested (LMM, random intercepts for both electrodes, p < 0.05): each load's rise above baseline, and high - low
if calc_tc:
    if not tc_pt:
        raise RuntimeError(f"no {sp_name} pair had at least 5 clean trials in each load")
    tc_pt, tc_cha, tc_chb = np.array(tc_pt), np.array(tc_cha), np.array(tc_chb)
    A = {c: np.array(tc_A[c]) for c in tc_conds}                              # [n_pairs, n_win]
    Fl = {c: np.array(tc_S[c]) for c in tc_conds}
    Ex = {c: A[c] - Fl[c] for c in tc_conds}                                   # excess over each load's own chance floor (the trial counts differ)
    with np.errstate(invalid='ignore', divide='ignore'):
        D = {c: (Ex[c] - Ex[c][:, tbm].mean(axis=1, keepdims=True)) / (lambda v: np.where(v > 0, v, np.nan))(Ex[c][:, tbm].std(axis=1, ddof=1, keepdims=True)) for c in tc_conds}
        D_test = {c: D[c] - D[c][:, tbm].mean(axis=1, keepdims=True) for c in tc_conds}   # what each vs-baseline bar tests
    n_u = len(tc_pt)
    txc = (sp_times >= -0.25 - 1e-6) & (sp_times <= 6.0 + 1e-6)
    ti = np.where(txc)[0][::5]                                                 # the window centres tested
    print(f"\nFig4c lower: {sp_name} imaginary coherence 4-8 Hz, encoding [low, high, all trials], {len(tc_pt)} pairs over {len(set(tc_pt))} participants")
    print('  trials per pair: ' + ' | '.join(f"{c} {min(tc_ntr[c])}-{max(tc_ntr[c])}, floor {Fl[c].mean():.4f}" for c in tc_conds))
    print(f"  baseline: {int(tbm.sum())} windows centred {sp_times[tbm][0]:+.2f} to {sp_times[tbm][-1]:+.2f} s | z")

    # each load against its own baseline (rises only), and high - low (two-sided)
    tests = [(f'{c} vs baseline', D_test[c], True) for c in tc_conds] + [('high - low', D['high'] - D['low'], False)]
    near = ti[np.argmin(np.abs(np.subtract.outer(np.arange(len(sp_times)), ti)), axis=1)]   # each window takes the result of its nearest tested centre
    cols = {'Time (s)': sp_times[txc]}
    for c in tc_conds:
        cols[f'{c} mean'] = D[c].mean(axis=0)[txc]
        cols[f'{c} SEM'] = (D[c].std(axis=0, ddof=1) / np.sqrt(n_u))[txc]
    for lbl, Dt, rise in tests:
        pv = np.asarray(lme_wald(Dt[:, ti], tc_pt, tc_cha, tc_chb, random=sp_random, verbose=False)['p_z'], float)
        up = np.nanmean(Dt[:, ti], axis=0) > 0
        hit = (np.nan_to_num(pv, nan=1.0) < 0.05) & (up if rise else True)
        sgw = hit[np.searchsorted(ti, near)] & txc
        runs = np.where(np.diff(np.r_[False, sgw, False].astype(int)))[0].reshape(-1, 2)
        print(f"  {lbl}: mixed model over {len(Dt)} pairs, {len(ti)} centres, uncorrected, alpha 0.05" + ('  [rises only]' if rise else '  [both directions]'))
        for a_, b_ in runs:
            print(f"    {sp_times[a_]:+.2f} to {sp_times[b_ - 1]:+.2f} s   mean {np.nanmean(Dt[:, a_:b_]):+.4f}")
        if not len(runs):
            print("    nothing at p < 0.05")
        pw = np.full(len(sp_times), np.nan)
        pw[ti] = pv
        cols[f'p: {lbl}'] = pw[txc]
        cols[f'Significant: {lbl}'] = sgw[txc].astype(int)
    source.drop(sheet_name, 'Fig4c lower:')
    source.add(sheet_name, f"Fig4c lower: {sp_name} imaginary coherence 4-8 Hz over time, low vs high (z)", cols)


######################## Fig4d, Fig4e: spectral Granger against trial shuffles ########################
def gc_cols(obs, flo, na, nb, pt_, cha_, chb_, ind='  '):
    """Per direction above chance and direction against direction (corrected, absolute): printed, and as panel columns."""
    cols = {}
    for j, (src, tgt) in enumerate(((na, nb), (nb, na))):
        rr = lme_wald((obs[:, j] - flo[:, j])[:, None], pt_, cha_, chb_, random=gc_random, verbose=False)   # group test on the floor-corrected GC
        est, se, pv = float(rr['est'][0]), float(rr['se'][0]), float(rr['p_z'][0])
        print(f"{ind}{src} -> {tgt}: observed {obs[:, j].mean():.5f}, floor {flo[:, j].mean():.5f}, above chance {est:+.5f} +- {se:.5f} nats, p = {pv:.3g}" + (stars(pv) or '  ns'))
        cols[f'{src} to {tgt} observed (nats)'] = obs[:, j]
        cols[f'{src} to {tgt} chance (nats)'] = flo[:, j]
        cols[f'p {src} to {tgt} above chance'] = np.array([pv])
    # direction against direction, once on the floor-corrected values and once on the observed ones; the plot uses the one matching what it draws
    for what, dd in (('corrected', (obs[:, 0] - flo[:, 0]) - (obs[:, 1] - flo[:, 1])), ('absolute', obs[:, 0] - obs[:, 1])):
        rr = lme_wald(dd[:, None], pt_, cha_, chb_, random=gc_random, verbose=False)
        print(f"{ind}{na} - {nb} ({what}): {float(rr['est'][0]):+.5f} +- {float(rr['se'][0]):.5f} nats, p = {float(rr['p_z'][0]):.3g}")
        cols[f'p {na} to {nb} vs {nb} to {na} ({what})'] = np.array([float(rr['p_z'][0])])
        cols[f'estimate {na} to {nb} minus {nb} to {na} ({what}, nats)'] = np.array([float(rr['est'][0])])
    return cols


for key, cfg in (gc_panels.items() if calc_gc else []):
    r_ = gc_res[key]
    ga, gb = cfg['rois']
    na, nb = roi_names[ga], roi_names[gb]
    if not r_['pt']:
        print(f"\n{key}: no {na}-{nb} pair with at least 5 trials")
        continue
    obs, flo = np.array(r_['obs']), np.array(r_['floor'])                    # [n_pairs, 2]: A -> B, B -> A
    pt_, cha_, chb_, ntr_ = (np.array(r_[f]) for f in ('pt', 'cha', 'chb', 'ntr'))
    print(f"\n{key}: {na} <-> {nb} Granger {cfg['band'][0]:g}-{cfg['band'][1]:g} Hz, {cfg['window'][0]:g}-{cfg['window'][1]:g} s after encoding onset [{cfg['condition']}], {len(obs)} pairs / {len(set(pt_))} participants, median {np.median(ntr_):.0f} trials, {gc_n_perm} shuffles each")
    cols = gc_cols(obs, flo, na, nb, pt_, cha_, chb_)
    source.drop(sheet_name, f'{key}:')
    source.drop(sheet_name, f'{key} delay:')

    # delay: phase difference per pair folded by 180 deg (a contact across a source flips the sign), peak of the PLV-weighted density
    # (von Mises kappa 8 on the doubled angle), 95% CI from 1000 participant resamples
    v = np.array(r_['dl'])
    wrap = lambda x: np.angle(np.exp(1j * x))
    ph = wrap(2 * np.angle(v)) / 2                                             # [-90, 90] deg, in rad
    wt = np.abs(v)
    grid = np.radians(np.linspace(-90, 90, 361))
    dens = lambda ph_, w_: (w_[:, None] * vonmises.pdf(2 * grid[None], 8, loc=2 * ph_[:, None])).sum(0) / w_.sum()
    mode = float(grid[np.argmax(dens(ph, wt))])
    rng_d = np.random.default_rng(0)
    pts = np.unique(pt_)
    boot = []
    for _ in range(1000):
        ix = np.concatenate([np.where(pt_ == u)[0] for u in rng_d.choice(pts, len(pts), replace=True)])
        boot.append(grid[np.argmax(dens(ph[ix], wt[ix]))])
    ci = mode + np.percentile(wrap(2 * (np.array(boot) - mode)) / 2, [2.5, 97.5])
    def rayleigh(x):
        n_, R_ = len(x), np.abs(np.mean(np.exp(1j * x)))
        return R_, float(min(np.exp(np.sqrt(1 + 4 * n_ + 4 * (n_ ** 2 - (n_ * R_) ** 2)) - (1 + 2 * n_)), 1.0))
    Rp, pp_ = rayleigh(2 * ph)
    Rs, ps_ = rayleigh(np.array([np.angle(np.mean(np.exp(2j * ph[pt_ == u]))) for u in pts]))
    fc = float(np.mean(cfg['band']))
    ms = lambda r: 1000 * np.degrees(r) / 360 / fc
    print(f"  delay (folded by 180 deg, + = {na} leads): peak {np.degrees(mode):+.0f} deg [{np.degrees(ci[0]):+.0f}, {np.degrees(ci[1]):+.0f}] = {ms(mode):+.0f} ms [{ms(ci[0]):+.0f}, {ms(ci[1]):+.0f}] at {fc:g} Hz | PLV median {np.median(np.abs(v)):.2f}")
    print(f"  axial Rayleigh: pairs R = {Rp:.2f}, p = {pp_:.3g} | participants R = {Rs:.2f}, p = {ps_:.3g} (n = {len(pts)})")
    edges = np.arange(-90, 100, 10)                                            # 10 deg bins
    source.add(sheet_name, f"{key} delay: {na}-{nb} phase difference folded, {cfg['band'][0]:g}-{cfg['band'][1]:g} Hz, {cfg['window'][0]:g}-{cfg['window'][1]:g}s", {
        f'Folded phase difference per pair (deg, + = {na} leads)': np.degrees(ph), 'PLV per pair': np.abs(v),
        'Bin centre (deg)': (edges[:-1] + edges[1:]) / 2, 'Pairs per bin': np.histogram(np.degrees(ph), bins=edges)[0],
        'Most common phase difference (deg)': np.array([np.degrees(mode)]), 'CI low (deg)': np.array([np.degrees(ci[0])]), 'CI high (deg)': np.array([np.degrees(ci[1])]),
        f'Delay at {fc:g} Hz (ms)': np.array([ms(mode)]), 'Axial Rayleigh p (pairs)': np.array([pp_]), 'Axial Rayleigh p (participants)': np.array([ps_])})
    source.add(sheet_name, f"{key}: {na}-{nb} Granger {cfg['band'][0]:g}-{cfg['band'][1]:g} Hz, {cfg['window'][0]:g}-{cfg['window'][1]:g}s, {cfg['condition']} trials, VAR order {gc_order}", cols)

    # time-reversed Granger: net direction (A -> B minus B -> A) forward and backward, on the floor-corrected and on the observed values; a genuine lead has opposite signs, and forward minus reversed tests it
    obs_r, flo_r = np.array(r_['obs_r']), np.array(r_['floor_r'])
    print("  time-reversed, per direction:")
    rcols = gc_cols(obs_r, flo_r, na, nb, pt_, cha_, chb_, ind='    ')        # same columns as the forward panel, so the plot draws it the same way
    for kind, net_f, net_r in (('corrected', (obs[:, 0] - flo[:, 0]) - (obs[:, 1] - flo[:, 1]), (obs_r[:, 0] - flo_r[:, 0]) - (obs_r[:, 1] - flo_r[:, 1])),
                               ('absolute', obs[:, 0] - obs[:, 1], obs_r[:, 0] - obs_r[:, 1])):
        print(f"  time-reversed ({na} to {nb} minus {nb} to {na}, {kind}):")
        rev = {}
        for what, dd in (('forward', net_f), ('reversed', net_r), ('forward minus reversed', net_f - net_r)):
            rr = lme_wald(dd[:, None], pt_, cha_, chb_, random=gc_random, verbose=False)
            rev[what] = (float(rr['est'][0]), float(rr['se'][0]), float(rr['p_z'][0]))
            print(f"    {what:23s} {rev[what][0]:+.5f} +- {rev[what][1]:.5f} nats, p = {rev[what][2]:.3g}" + stars(rev[what][2]))
        flips = np.sign(net_f) == -np.sign(net_r)
        print(f"    sign flips under reversal in {int(flips.sum())}/{len(flips)} pairs ({100 * flips.mean():.0f}%)")
        rcols.update({f'{na} to {nb} minus {nb} to {na} forward ({kind}, nats)': net_f, f'{na} to {nb} minus {nb} to {na} reversed ({kind}, nats)': net_r})
        rcols.update({f'estimate {w} ({kind}, nats)': np.array([rev[w][0]]) for w in rev})
        rcols.update({f'p {w} ({kind})': np.array([rev[w][2]]) for w in rev})
    source.drop(pairs_sheet, f'SFig1 {key} reversed:')
    source.add(pairs_sheet, f"SFig1 {key} reversed: {na}-{nb} Granger forward vs time-reversed, {cfg['band'][0]:g}-{cfg['band'][1]:g} Hz, {cfg['window'][0]:g}-{cfg['window'][1]:g}s, {cfg['condition']} trials, VAR order {gc_order}", rcols)

    # other VAR orders, forward only: the same pairs, trials and shuffles, only the model order differs
    source.drop(pairs_sheet, f'SFig1 {key} order ')
    for o in gc_orders_extra:
        print(f"  VAR order {o} (main {gc_order}):")
        ocols = gc_cols(np.array(r_[f'obs_o{o}']), np.array(r_[f'floor_o{o}']), na, nb, pt_, cha_, chb_, ind='    ')
        source.add(pairs_sheet, f"SFig1 {key} order {o}: {na}-{nb} Granger {cfg['band'][0]:g}-{cfg['band'][1]:g} Hz, {cfg['window'][0]:g}-{cfg['window'][1]:g}s, {cfg['condition']} trials, VAR order {o}", ocols)


######## Save ########
if any_part:
    source.save()
