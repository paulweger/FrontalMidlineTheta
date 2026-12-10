"""
Per-participant encoding, retrieval and time-domain calculations from the preprocessed data.
Run preprocessing.py first. Everything is saved to Data/Saved_values.
"""
import csv
import os
import pickle
import sys
import numpy as np
from scipy.stats import t as _tdist
from scipy.stats import ttest_1samp as _ttest
script_dir = os.path.dirname(os.path.abspath(__file__))                      # Memory/Code/Preprocessing
code_dir   = os.path.dirname(script_dir)                                     # Memory/Code: functions.py lives here
sys.path.insert(0, code_dir)
from functions import (trial_statistics, compute_trial_spectra, trial_exclusion,
                       paired_t_per_channel, report_t, save_all_channel_spectrograms, SourceData)


########## Output #########
calc_bandpower    = True            # True | False
calc_spectrum     = True            # True | False
calc_timedomain   = True            # True | False
calc_spectrograms = False           # True | False  (slow & large)
calc_sig_rois     = True            # True | False  (SFig1: % of theta-significant electrodes per ROI)
########## Data ###########
data_dir          = os.path.join(os.path.dirname(code_dir), 'Data')          # Memory/Data
raw_directory     = os.path.join(data_dir, 'Raw')                            # clean raw eeg (time x channels)
marker_directory  = os.path.join(data_dir, 'Marker')
channel_directory = os.path.join(data_dir, 'Channel_names')
data_directory    = os.path.join(data_dir, 'Preprocessed')                   # band power (preprocessing.py)
elecloc_directory = os.path.join(data_dir, 'Electrode_locations')
save_dir          = os.path.join(data_dir, 'Saved_values')
participant_array = [f'P{i:02d}' for i in range(1, 15)]                      # P01 - P14
bands             = ['theta', 'hfa']
fs                = 1024                                                     # Hz
###########################


def save_pickle(path, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved {os.path.relpath(path, save_dir)} ({os.path.getsize(path) / 1e6:.0f} MB)")


def spectrum_stats(z_all, keep_masks):
    n_freqs, n_channels = z_all.shape[1:]
    z_mean = np.full((n_freqs, n_channels), np.nan)
    z_std  = np.full((n_freqs, n_channels), np.nan)
    sig    = np.zeros((n_freqs, n_channels), dtype=bool)
    for ch in range(n_channels):
        z_clean = z_all[keep_masks[:, ch], :, ch]                              # [n_clean, n_freqs]
        if z_clean.shape[0] < 2:
            continue
        z_mean[:, ch] = z_clean.mean(axis=0)
        z_std[:, ch]  = z_clean.std(axis=0)
        _, p_vals = _ttest(z_clean, 0, axis=0)
        sig[:, ch] = p_vals < 0.05
    return z_mean, z_std, sig


roi_names = {0: 'Rest', 1: 'Hippocampus', 2: 'ACC', 3: 'dmPFC', 4: 'dlPFC', 5: 'SMA'}
sig_count = {r: [0, 0] for r in range(1, 6)}                                    # roi -> [significant, tested], summed over participants

# Stored with every output file, so each file documents how it was made
params = {'fs': fs, 'trial_rejection_z': 10, 'f_min': 1, 'f_max': 200, 'sigma_smooth': 3.0,
          'encoding_seconds': 3.5, 'baseline_seconds': 0.5, 'baseline_spectrum_seconds': 1.0,
          'retrieval_postenc_s': 3, 'retr_pre_s': 2, 'retr_post_s': 2, 'timedomain_baseline_s': 2.0,
          'tval_baseline': (-1.0, -0.25), 'tval_encoding_window': (0, 3.5), 'tval_band': 'theta'}


######## Loop over participants ########
for participant in participant_array:
    print(f"\n{'='*40}\n-> Participant: {participant}")

    # Memory-mapped, so only the windows that are cut get read into RAM
    eeg = np.load(os.path.join(raw_directory, f'{participant}_eeg.npy'), mmap_mode='r')
    allmarker = np.load(os.path.join(marker_directory, f'{participant}_marker.npy'), allow_pickle=True).item()
    chanNames = np.load(os.path.join(channel_directory, f'{participant}_chanNames.npy'), allow_pickle=True)

    # Marker statistics (encoding = 3.5 s from onset)
    trial_stats = trial_statistics(allmarker['marker'], allmarker['index'], fs=fs, encoding_seconds=3.5)
    idx_start_encoding = trial_stats['idx_start_encoding']
    idx_end_encoding   = trial_stats['idx_end_encoding']
    trial_success      = trial_stats['success']            # [n_trials] 1 = solved (all 7 correct), else 0
    trial_difficulty   = trial_stats['difficulty']         # [n_trials] 0 = easy, 1 = hard
    last_click         = trial_stats['last_click']         # [n_trials] EEG sample of the last click
    print(f"  {len(idx_start_encoding)} complete trials")

    # ---- Keep the trials where every window of every output fits in the recording ----
    # 2 s before onset (time-domain baseline), 3 s after encoding and 2 s around the last click,
    # plus half a spectrogram window (256 samples) on both sides
    n_samp = eeg.shape[0]
    pad = 128
    sel = ((idx_start_encoding - fs * 2.0 >= 0) & (idx_end_encoding + fs * 3 + pad <= n_samp)
           & (last_click - fs * 2 - pad >= 0) & (last_click + fs * 2 + pad <= n_samp))
    idx_start_encoding = idx_start_encoding[sel]
    idx_end_encoding   = idx_end_encoding[sel]
    trial_success      = trial_success[sel]
    trial_difficulty   = trial_difficulty[sel]
    last_click         = last_click[sel]
    print(f"  {int(sel.sum())}/{len(sel)} trials kept")

    # Electrode locations, not used in any calculation, so a missing file only leaves them unknown
    path_patient = os.path.join(elecloc_directory, f'electrode_locations_{participant}.csv')
    electrode_dict = {}
    if os.path.exists(path_patient):
        with open(path_patient, newline='') as f:
            for r in csv.DictReader(f):
                electrode_dict[str(r['electrode_name_1']).strip()] = (r['location'], r['ROI'])
    else:
        print(f"  No electrode location file for {participant}: locations saved as UNKNOWN")
    chanLocations = np.array([electrode_dict.get(str(c).strip(), ("UNKNOWN LOCATION", "UNKNOWN ROI"))[0] for c in chanNames])
    chanROI = np.array([electrode_dict.get(str(c).strip(), ("UNKNOWN LOCATION", "UNKNOWN ROI"))[1] for c in chanNames])

    # Baseline distribution for z-scoring: pre-onset window immediately before encoding onset
    idx_base_start          = idx_start_encoding - fs * 0.5            # power & spectrogram baseline (0.5 s)
    idx_base_spectrum_start = idx_start_encoding - fs * 1.0            # Welch spectrum baseline (1 s)
    baseline_raw = np.array([eeg[int(bs):int(s), :] for bs, s in zip(idx_base_spectrum_start, idx_start_encoding)])
    _, baseline_psd = compute_trial_spectra(baseline_raw, fs=fs, f_min=1, f_max=200, sigma=3.0)
    psd_mean = baseline_psd.mean(axis=0)                                           # [n_freqs, n_channels]
    psd_std  = np.maximum(baseline_psd.std(axis=0), 1e-12)
    del baseline_raw, baseline_psd

    # Encoding trial spectrum (needed for the trial exclusion)
    trials_raw = np.array([eeg[int(start):int(end), :] for start, end in zip(idx_start_encoding, idx_end_encoding)])
    freqs, trial_psd = compute_trial_spectra(trials_raw, fs=fs, f_min=1, f_max=200, sigma=3.0)
    enc_spectrum_z_all = ((trial_psd - psd_mean[None]) / psd_std[None]).astype(np.float32)   # [n_trials, n_freqs, n_channels]
    del trials_raw, trial_psd

    # Trial exclusion (z > 10)
    keep_masks, n_rejected_ch = trial_exclusion(enc_spectrum_z_all, 10)
    total_rejected = n_rejected_ch.sum()
    if total_rejected:
        print(f"  Noisy trials: {total_rejected} removed across channels (max per channel: {n_rejected_ch.max()})")

    # ---- Condition selectors: condition AND artifact-clean, per channel ----
    cond_success = trial_success == 1                                              # [n_trials]
    cond_failure = trial_success == 0                                              # [n_trials]
    select_trial_success       = cond_success[:, None] & keep_masks                             # [n_trials, n_channels]
    select_trial_failure       = cond_failure[:, None] & keep_masks                             # [n_trials, n_channels]
    select_easy_correct_trials = (cond_success & (trial_difficulty == 0))[:, None] & keep_masks # [n_trials, n_channels]
    select_hard_correct_trials = (cond_success & (trial_difficulty == 1))[:, None] & keep_masks # [n_trials, n_channels]
    print(f"  Usable trials: "
          f"{int(np.median(select_trial_success.sum(axis=0)))} success, "
          f"{int(np.median(select_trial_failure.sum(axis=0)))} failure, "
          f"{int(np.median(select_easy_correct_trials.sum(axis=0)))} easy, "
          f"{int(np.median(select_hard_correct_trials.sum(axis=0)))} hard")

    idx_retr_start = last_click - fs * 2                   # [n_trials]  end-of-trial window start (0 = last click)
    idx_retr_end   = last_click + fs * 2                   # [n_trials]  end-of-trial window end
    idx_post_end   = idx_end_encoding + fs * 3             # [n_trials]  3 s post-encoding window

    # Same block in every output file, so each file can be used on its own
    general = {
        'participant'               : participant,
        'fs'                        : fs,                                          # Hz
        'channels'                  : chanNames,                                   # [n_channels]
        'location'                  : chanLocations,                               # [n_channels]
        'roi'                       : chanROI,                                     # [n_channels]
        'roi_column'                : 'ROI',
        'trial_success'             : trial_success,                               # [n_trials]  1 = solved (all 7 correct), else 0
        'trial_difficulty'          : trial_difficulty,                            # [n_trials]  0 = easy, 1 = hard
        'trial_keep_masks'          : keep_masks,                                  # [n_trials, n_channels]  bool
        'select_trial_success'      : select_trial_success,                        # [n_trials, n_channels]  bool
        'select_trial_failure'      : select_trial_failure,                        # [n_trials, n_channels]  bool
        'select_easy_correct_trials': select_easy_correct_trials,                  # [n_trials, n_channels]  bool
        'select_hard_correct_trials': select_hard_correct_trials,                  # [n_trials, n_channels]  bool
        'params'                    : params,
    }

    # Retrieval = 3 s after encoding (weight 3/5) + 2 s before the last click (weight 2/5)
    w_postenc, w_preclick = 3 / 5, 2 / 5


    ###################### T-values ######################
    # Paired t of band power (encoding 0-3.5 s, retrieval) against the pre-onset baseline (-1 to -0.25 s),
    # over each channel's successful clean trials. p-values are uncorrected.
    tval_results = {}
    for band in bands:
        print(f"  -- T-values: {band}")
        band_data = np.load(os.path.join(data_directory, f'{participant}_{band}.npy'), mmap_mode='r')
        tval_base = np.array([band_data[int(s - fs * 1.0):int(s - fs * 0.25), :].mean(axis=0)
                              for s in idx_start_encoding])                        # [n_trials, n_channels]
        tval_enc = np.array([band_data[int(s):int(s + fs * 3.5), :].mean(axis=0)
                             for s in idx_start_encoding])                         # [n_trials, n_channels]
        tval_retr = np.array([band_data[int(e):int(pe), :].mean(axis=0)
                              for e, pe in zip(idx_end_encoding, idx_post_end)])   # [n_trials, n_channels]
        tval_pre_click = np.array([band_data[int(c - fs * 2):int(c), :].mean(axis=0) for c in last_click])
        tval_retr = w_postenc * tval_retr + w_preclick * tval_pre_click            # [n_trials, n_channels]
        del band_data

        tval_results[band] = {}
        for phase, activity in (('encoding', tval_enc), ('retrieval', tval_retr)):
            t_values, p_values, n_used = paired_t_per_channel(activity, tval_base, select_trial_success)
            report_t(phase, t_values, p_values, chanNames, n_used)
            tval_results[band].update({f'tvalues_{phase}': t_values, f'pvalues_{phase}': p_values,
                                       f'n_trials_{phase}': n_used})
            tval_dir = os.path.join(save_dir, 'tvalues', phase, band)
            os.makedirs(tval_dir, exist_ok=True)
            np.savez(os.path.join(tval_dir, f'{participant}_tvalues_{band}.npz'), chanNames=np.array(chanNames),
                     tvalues=t_values, pvalues=p_values, n_trials=n_used)

    # Theta-significant electrodes per ROI (p < 0.05 in encoding or retrieval); tested = a finite p in both phases
    if calc_sig_rois:
        roi_int = np.array([int(r) if str(r).strip().lstrip('-').isdigit() else -1 for r in chanROI])
        pe, pr = (np.asarray(tval_results['theta'][f'pvalues_{ph}'], float) for ph in ('encoding', 'retrieval'))
        tested = np.isfinite(pe) & np.isfinite(pr)
        sig = ((np.nan_to_num(pe, nan=1.0) < 0.05) | (np.nan_to_num(pr, nan=1.0) < 0.05)) & tested
        for r in sig_count:
            sig_count[r][0] += int((sig & (roi_int == r)).sum())
            sig_count[r][1] += int((tested & (roi_int == r)).sum())


    ###################### Spectrum analysis ######################
    if calc_spectrum:
        enc_spectrum_z_mean, enc_spectrum_z_std, enc_spectrum_sig = spectrum_stats(enc_spectrum_z_all, keep_masks)

        retr_post_enc = np.array([eeg[int(e):int(e + fs * 3), :] for e in idx_end_encoding])        # [n_trials, time, n_channels]
        _, psd_post_enc = compute_trial_spectra(retr_post_enc, fs=fs, f_min=1, f_max=200, sigma=3.0)
        del retr_post_enc
        retr_pre_click = np.array([eeg[int(c - fs * 2):int(c), :] for c in last_click])              # [n_trials, time, n_channels]
        _, psd_pre_click = compute_trial_spectra(retr_pre_click, fs=fs, f_min=1, f_max=200, sigma=3.0)
        retr_psd = w_postenc * psd_post_enc + w_preclick * psd_pre_click           # [n_trials, n_freqs, n_channels]
        del retr_pre_click, psd_pre_click, psd_post_enc
        retr_spectrum_z_all = ((retr_psd - psd_mean[None]) / psd_std[None]).astype(np.float32)   # [n_trials, n_freqs, n_channels]
        del retr_psd
        retr_spectrum_z_mean, retr_spectrum_z_std, retr_spectrum_sig = spectrum_stats(retr_spectrum_z_all, keep_masks)

        save_pickle(os.path.join(save_dir, 'spectrum', f'{participant}_spectrum.pkl'), {
            **general,
            'freqs'                   : freqs,                                     # [n_freqs]
            'encodingSpectrum_z_mean' : enc_spectrum_z_mean,                       # [n_freqs, n_channels]  mean z-score (clean trials)
            'encodingSpectrum_z_std'  : enc_spectrum_z_std,                        # [n_freqs, n_channels]
            'encodingSpectrum_sig'    : enc_spectrum_sig,                          # [n_freqs, n_channels]  bool, t-test vs 0
            'encodingSpectrum_z_all'  : enc_spectrum_z_all,                        # [n_trials, n_freqs, n_channels]  float32
            'retrievalSpectrum_z_mean': retr_spectrum_z_mean,                      # [n_freqs, n_channels]  mean z-score (clean trials)
            'retrievalSpectrum_z_std' : retr_spectrum_z_std,                       # [n_freqs, n_channels]
            'retrievalSpectrum_sig'   : retr_spectrum_sig,                         # [n_freqs, n_channels]  bool, t-test vs 0
            'retrievalSpectrum_z_all' : retr_spectrum_z_all,                       # [n_trials, n_freqs, n_channels]  float32
        })
        del retr_spectrum_z_all
    del enc_spectrum_z_all


    ################## Band power analysis ##################
    for band in (bands if calc_bandpower else []):
        print(f"  -- Band: {band}")
        band_data = np.load(os.path.join(data_directory, f'{participant}_{band}.npy'), mmap_mode='r')
        trials = np.array([band_data[int(start - fs * 0.5):int(end + fs * 3), :]
                           for start, end in zip(idx_start_encoding, idx_end_encoding)])
        encoding_time = np.arange(trials.shape[1]) / fs - 0.5                      # [time] s, 0 = encoding onset

        # Baseline correct power against the 0.5 s pre-onset window and exclude trials
        base_power_trials = np.array([band_data[int(s - fs * 0.5):int(s), :].mean(axis=0)
                                      for s in idx_start_encoding])                # [n_trials, n_channels]  uncorrected
        # Correction constant: mean over each channel's artifact-free trials only
        baseline = np.full(base_power_trials.shape[1], np.nan)                     # [n_channels]
        has_clean = keep_masks.sum(axis=0) > 0
        baseline[has_clean] = np.nanmean(np.where(keep_masks, base_power_trials, np.nan)[:, has_clean], axis=0)
        if not has_clean.all():
            print(f"    {int((~has_clean).sum())} channel(s) with no artifact-free trial -> baseline NaN")

        # Uncorrected per-trial mean power (subset later with the select_* masks)
        enc_power_trials = np.array([band_data[int(s):int(e), :].mean(axis=0)
                                     for s, e in zip(idx_start_encoding, idx_end_encoding)])  # [n_trials, n_channels]
        trials = (trials - baseline).astype(np.float16)
        for ch in range(trials.shape[2]):
            trials[~keep_masks[:, ch], :, ch] = np.nan

        # Time-resolved power
        n_clean_pc = np.isfinite(trials).sum(axis=0)                               # [time, n_channels]
        n_eff      = np.maximum(n_clean_pc, 2)                                     # guards SEM / df where n < 2
        with np.errstate(invalid='ignore'):
            power_mean = np.nanmean(trials, axis=0)                                # [time, n_channels]
            power_std  = np.nanstd(trials, axis=0, ddof=1)                         # [time, n_channels]
        power_sem  = power_std / np.sqrt(n_eff)                                    # [time, n_channels]
        t_stat     = power_mean / power_sem                                        # [time, n_channels]
        power_sig  = (2 * _tdist.sf(np.abs(t_stat), n_eff - 1)) < 0.05             # [time, n_channels]  bool
        power_sig &= n_clean_pc >= 2                                               # no significance without trials

        # Uncorrected per-trial post-encoding power
        retr_post_enc_pow = np.array([band_data[int(e):int(pe), :].mean(axis=0)
                                      for e, pe in zip(idx_end_encoding, idx_post_end)])  # [n_trials, n_channels]

        # Trial-end time-resolved power
        retr = np.array([band_data[int(s):int(e), :] for s, e in zip(idx_retr_start, idx_retr_end)])  # [n_trials, time, n_channels]
        retrieval_time = np.arange(retr.shape[1]) / fs - 2                         # [time] s, 0 = last click
        retr = (retr - baseline).astype(np.float16)
        for ch in range(retr.shape[2]):
            retr[~keep_masks[:, ch], :, ch] = np.nan
        n_clean_retr    = np.maximum(keep_masks.sum(axis=0), 1)                    # [n_channels]
        retr_power_mean = np.nanmean(retr, axis=0)                                 # [time, n_channels]
        retr_power_std  = np.nanstd(retr, axis=0, ddof=1)                          # [time, n_channels]
        retr_power_sem  = retr_power_std / np.sqrt(n_clean_retr)                   # [time, n_channels]
        retr_t_stat     = retr_power_mean / retr_power_sem                         # [time, n_channels]
        retr_power_sig  = (2 * _tdist.sf(np.abs(retr_t_stat), n_clean_retr - 1)) < 0.05

        save_pickle(os.path.join(save_dir, 'bandpower', band, f'{participant}_bandpower_{band}.pkl'), {
            **general,
            'band'                : band,
            # -------- T-values, p-values (uncorrected) and trial counts, [n_channels] each -------- #
            **tval_results[band],
            # -------- Per-trial power (uncorrected; subset with the select_* masks) -------- #
            'baseline_power'      : base_power_trials.astype(np.float16),          # [n_trials, n_channels]  pre-onset window
            'encoding_power'      : enc_power_trials.astype(np.float16),           # [n_trials, n_channels]  encoding window
            'retrieval_power'     : retr_post_enc_pow.astype(np.float16),          # [n_trials, n_channels]  post-encoding window
            # -------- Power time series -------- #
            'encoding_time'       : encoding_time,                                 # [time]  s, 0 = encoding onset
            'encodingPowerSegment': trials,                                        # [n_trials, time, n_channels]  NaN where excluded
            'encoding_power_mean' : power_mean.astype(np.float16),                 # [time, n_channels]
            'encoding_power_sem'  : power_sem.astype(np.float16),                  # [time, n_channels]
            'encoding_power_sig'  : power_sig,                                     # [time, n_channels]  bool, t-test vs 0
            'retrieval_time'        : retrieval_time,                              # [time]  s, 0 = last click
            'retrievalPowerSegment' : retr,                                        # [n_trials, time, n_channels]  baseline-corrected, NaN where excluded
            'retrieval_power_mean'  : retr_power_mean.astype(np.float16),          # [time, n_channels]
            'retrieval_power_sem'   : retr_power_sem.astype(np.float16),           # [time, n_channels]
            'retrieval_power_sig'   : retr_power_sig,                              # [time, n_channels]  bool, t-test vs 0
        })
        del band_data, trials, retr


    ###################### Time-domain segments ######################
    if calc_timedomain:
        # Raw EEG from 2 s before onset to 3 s after encoding, and 2 s around the last click
        encoding_segment = np.array([eeg[int(start - fs * 2.0):int(end + fs * 3), :]
                                     for start, end in zip(idx_start_encoding, idx_end_encoding)])  # [n_trials, time, n_channels]
        encoding_time = np.arange(encoding_segment.shape[1]) / fs - 2.0            # [time] s, 0 = encoding onset
        baseline_mean = encoding_segment[:, :int(fs * 2.0), :].mean(axis=1).astype(np.float32)   # [n_trials, n_channels]
        encoding_segment = np.ascontiguousarray(encoding_segment.transpose(2, 0, 1)).astype(np.float16)  # [n_channels, n_trials, time]
        print(f"  Encoding segment: {encoding_segment.shape} (channels, trials, time), {encoding_time[0]:.2f} to {encoding_time[-1]:.2f} s")

        retrieval_segment = np.array([eeg[int(s):int(e), :] for s, e in zip(idx_retr_start, idx_retr_end)])  # [n_trials, time, n_channels]
        retrieval_time = np.arange(retrieval_segment.shape[1]) / fs - 2            # [time] s, 0 = last click
        retrieval_segment = np.ascontiguousarray(retrieval_segment.transpose(2, 0, 1)).astype(np.float16)  # [n_channels, n_trials, time]
        print(f"  Retrieval segment: {retrieval_segment.shape} (channels, trials, time), {retrieval_time[0]:.2f} to {retrieval_time[-1]:.2f} s")

        save_pickle(os.path.join(save_dir, 'timedomain', f'{participant}_timedomain.pkl'), {
            **general,
            # -------- Theta t-values from the T-values section -------- #
            'tval_band'        : 'theta',
            'tvalue_encoding'  : tval_results['theta']['tvalues_encoding'],        # [n_channels]  NaN if too few trials
            'pvalue_encoding'  : tval_results['theta']['pvalues_encoding'],        # [n_channels]
            'n_used_encoding'  : tval_results['theta']['n_trials_encoding'],       # [n_channels]
            'tvalue_retrieval' : tval_results['theta']['tvalues_retrieval'],       # [n_channels]
            'pvalue_retrieval' : tval_results['theta']['pvalues_retrieval'],       # [n_channels]
            'n_used_retrieval' : tval_results['theta']['n_trials_retrieval'],      # [n_channels]
            # -------- Raw time-domain EEG -------- #
            'baseline_mean'    : baseline_mean,                                    # [n_trials, n_channels]  pre-onset mean (float32)
            'encoding_time'    : encoding_time,                                    # [time]  s, 0 = encoding onset
            'encoding_segment' : encoding_segment,                                 # [n_channels, n_trials, time]
            'retrieval_time'   : retrieval_time,                                   # [time]  s, 0 = last click
            'retrieval_segment': retrieval_segment,                                # [n_channels, n_trials, time]
        })
        del encoding_segment, retrieval_segment


    ############################# Spectrograms ###########################
    if calc_spectrograms:
        print("  Calculating spectrograms ...")
        spectro_kw = dict(fs=fs, ds_n_per_s=20, log_frequency_smoothing=True, freq_kernel_A=0.8, freq_kernel_p=0.65)
        save_all_channel_spectrograms(
            eeg, idx_start_encoding, idx_end_encoding, keep_masks, 0.5, 3,
            chanNames, chanLocations, chanROI, participant, save_dir,
            tag='encoding', **spectro_kw)
        save_all_channel_spectrograms(
            eeg, last_click, last_click, keep_masks, 2, 2,
            chanNames, chanLocations, chanROI, participant, save_dir,
            tag='retrieval', baseline_s=0.5, baseline_start=idx_base_start, **spectro_kw)
    del eeg
    print(f"  Done with {participant}")

######## SFig1: theta-significant electrodes per ROI ########
if calc_sig_rois:
    rows = [r for r in sig_count if sig_count[r][1]]
    pct = {r: 100 * sig_count[r][0] / sig_count[r][1] for r in rows}
    print(f"\ntheta power vs baseline (-1 to -0.25 s), p < 0.05 uncorrected, encoding or retrieval, {len(participant_array)} participants")
    print(f"  {'ROI':14s} {'sig':>5s} {'total':>6s} {'%':>7s}")
    for r in rows:
        print(f"  {roi_names[r]:14s} {sig_count[r][0]:5d} {sig_count[r][1]:6d} {pct[r]:6.1f}%")
    n_s, n_t = sum(sig_count[r][0] for r in rows), sum(sig_count[r][1] for r in rows)
    print(f"  {'total':14s} {n_s:5d} {n_t:6d} {100 * n_s / max(n_t, 1):6.1f}%")
    SourceData(os.path.join(save_dir, 'Source_data.xlsx')).add('SFig1', 'SFig1: theta-significant electrodes per region', {
        'Region': [roi_names[r] for r in rows], 'ROI code': rows, '% significant': [pct[r] for r in rows],
        'n significant': [sig_count[r][0] for r in rows], 'n total': [sig_count[r][1] for r in rows]}).save()

print("\nCalculation complete")
