'''
Compute normalized band power (HFA, theta) from the clean raw sEEG data.
Written by Paul Weger, 10.12.2026
paul.weger@maastrichtuniversity.nl

Input  (already rereferenced, normalized and filtered):
    Data/Raw/<PID>_eeg.npy              (time x channels)
Output:
    Data/Preprocessed/<PID>_<band>.npy  (time x channels), z-scored band power

Pipeline per band: band-pass filter -> |Hilbert| (envelope) -> Gaussian smoothing -> z-score.
Just press run.
'''
import os
import glob
import time
import numpy as np
import scipy.signal
from scipy.fftpack import next_fast_len
from scipy.ndimage import gaussian_filter1d


################################################################
# Settings
################################################################

script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir   = os.path.normpath(os.path.join(script_dir, '..', '..', 'Data'))    # Memory/Code/Preprocessing -> Memory/Data
raw_dir    = os.path.join(data_dir, 'Raw')
save_dir   = os.path.join(data_dir, 'Preprocessed')

bands      = {'hfa': [50, 150], 'theta': [4, 8]}
fs         = 1024           # Hz
chan_chunk = 16             # channels processed at once (limits memory use)
out_dtype  = np.float32     # dtype of saved band power
overwrite  = False          # recompute files that already exist


################################################################
# Main
################################################################

def band_power(eeg, fq_range, fs=1024, kernel_ms=250):
    """
    Normalized band power of eeg (time x channels):
    band-pass -> |Hilbert| -> Gaussian smoothing -> z-score per channel.
    """
    x = bandpass_filter(eeg, lowcut=fq_range[0], highcut=fq_range[1], fs=fs)
    x = hilbert_transform(x)
    x = gaussian_smooth(x, fs=fs, kernel_ms=kernel_ms)
    x = (x - np.mean(x, axis=0)) / np.std(x, axis=0)
    return x


def process_participant(eeg_path):
    pid = os.path.basename(eeg_path).split('_')[0]
    eeg = np.load(eeg_path, mmap_mode='r')
    n_time, n_chan = eeg.shape
    print(f'\n{pid}: {n_time} samples x {n_chan} channels ({n_time / fs / 60:.1f} min)')

    for band, fq_range in bands.items():
        out_path = os.path.join(save_dir, f'{pid}_{band}.npy')
        if os.path.exists(out_path) and not overwrite:
            print(f'  - {band}: exists, skipping')
            continue

        t0 = time.time()
        tmp_path = out_path + '.tmp'
        out = np.lib.format.open_memmap(tmp_path, mode='w+', dtype=out_dtype, shape=(n_time, n_chan))
        for start in range(0, n_chan, chan_chunk):
            stop = min(start + chan_chunk, n_chan)
            chunk = np.asarray(eeg[:, start:stop], dtype=np.float64)
            out[:, start:stop] = band_power(chunk, fq_range, fs=fs)
        out.flush()
        del out
        os.replace(tmp_path, out_path)      # only a complete file gets the final name
        print(f'  ✓ {band} {fq_range} Hz saved ({time.time() - t0:.0f} s)')


################################################################
# Helper functions
################################################################

def gaussian_smooth(data, fs=1024, kernel_ms=250):
    """
    Smooth the power with a symmetric kernel to even out power fluctuations
    Especially helps with noisy high-frequency power & average across trials/electrodes
    """
    sigma = (kernel_ms / 1000) * fs / 2.355  # convert FWHM in ms to sigma in samples
    return gaussian_filter1d(data, sigma=sigma, axis=0, mode='reflect')


def hilbert_transform(data):
    """
    Compute Hilbert transform to get the amplitude envelope = power
    """
    n_fourier = next_fast_len(data.shape[0])
    return np.abs(scipy.signal.hilbert(data, n_fourier, axis=0)[:data.shape[0]])


def bandpass_filter(data, lowcut=60, highcut=200, fs=1024, order=2):
    """
    Bandpass filter raw signal into desired range for frequency analysis
    data in shape (time x channels)
    """
    nyquist = 0.5 * fs
    b, a = scipy.signal.butter(order, [lowcut / nyquist, highcut / nyquist], btype='band')
    return scipy.signal.filtfilt(b, a, data, axis=0)  # Zero-phase filtering


if __name__ == '__main__':
    os.makedirs(save_dir, exist_ok=True)
    eeg_files = sorted(glob.glob(os.path.join(raw_dir, '*_eeg.npy')))
    print(f'Found {len(eeg_files)} participants in {raw_dir}')
    print(f'Bands: {bands}, fs {fs} Hz')
    for f in eeg_files:
        process_participant(f)
    print('\nDone.')
