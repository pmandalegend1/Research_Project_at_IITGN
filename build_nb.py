import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src): cells.append(nbf.v4.new_markdown_cell(src))
def code(src): cells.append(nbf.v4.new_code_cell(src))

# ---------------------------------------------------------------
md(r"""# Ensemble Signal Decomposition & Frequency-Band Extraction

**Replaces** the SNR-weighted blending ensemble in `Oscillatory_Filtering.ipynb`
(Butterworth + Wavelet + FFT-bandpass, weighted by `estimate_snr(raw, filtered)`).

**Why the old ensemble was dropped:**
`estimate_snr` defined `signal_power = mean(filtered^2)` and `noise_power = mean((raw-filtered)^2)`.
That ratio = *(power retained) / (power removed)* — a filter that changes the input the
least automatically gets the highest "SNR" and dominates the blend, regardless of
whether what it removed was real noise. It's self-referential, not a true SNR.

**New approach — CEEMDAN ensemble decomposition:**
- CEEMDAN (Complete Ensemble EMD with Adaptive Noise) decomposes the signal into a stack
  of **Intrinsic Mode Functions (IMFs)** — each IMF occupies its own frequency band, and
  `sum(IMFs) = original signal` exactly. This *is* an "ensemble" method in the
  literature (multiple noise-perturbed EMD runs, averaged), so it keeps the framing for
  the paper while removing the circular SNR weighting.
- Each IMF/band is then scored against a **noise-floor reference** that is independent
  of the decomposition itself:
  - If you have a machine-**OFF** segment (pure sensor/ambient noise, your mentor's new
    data format gives you this for free), point `noise_reference_path` at it.
  - If not yet available, the notebook falls back to estimating the noise floor from the
    high-frequency tail of this signal's own spectrum.
- Bands with `SNR_band_dB > threshold` are flagged as **justifiable/healthy** signal
  content; the rest are flagged as noise-dominated. The cleaned "ensemble" output is the
  sum of the justifiable bands — grounded in an external noise reference, not in how
  much each filter changed the raw trace.

**Scope of this notebook:** signal decomposition + per-band characterization + per-band
feature extraction only. No ML/prediction here.

**Upstream dependency:** run this once per ON-segment, after your run/stop state
detector has split the continuous stream into ON/OFF blocks.""")

# ---------------------------------------------------------------
md("## 0. Imports")
code(r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch, find_peaks
from scipy.fft import fft, fftfreq
from scipy.stats import entropy
from PyEMD import CEEMDAN
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (12, 4)
plt.rcParams['axes.grid'] = True""")

# ---------------------------------------------------------------
md(r"""## 1. Load data and parameters

`file_path` should point to **one ON-segment** (one continuous "machine running" block,
as produced by the state-detection step).

`noise_reference_path`: path to a corresponding **OFF-segment** CSV from the same sensor
(same columns). Set to `None` if you don't have one yet — the notebook will estimate a
noise floor from this signal's own high-frequency tail instead.""")
code(r"""file_path = "../CSV FILES (DATASET)/Trial 3_Centrifuge_cleaned.csv"
noise_reference_path = None   # e.g. "../CSV FILES (DATASET)/Trial 3_OFF_segment.csv"

time_col = "Time"
signal_col = "?R/R0"

snr_threshold_db = 0.0     # IMF kept as "signal" if SNR_band_dB > this
ceemdan_trials = 50         # lower (e.g. 20) for faster iteration, raise for final runs

df = pd.read_csv(file_path)
df.columns = df.columns.str.strip()
sig_col = next((c for c in df.columns if 'R' in c and '/' in c), signal_col)

time = df[time_col].values
signal = df[sig_col].values

dt = np.mean(np.diff(time))
fs = 1 / dt
nyq = fs / 2

print(f"Samples: {len(signal)}")
print(f"Duration: {time[-1]-time[0]:.2f} s")
print(f"Sampling rate: {fs:.2f} Hz | Nyquist: {nyq:.2f} Hz")""")

# ---------------------------------------------------------------
md(r"""## 2. Oscillatory sanity check

Same check as `Oscillatory_Filtering.ipynb` — confirms the segment is genuinely
oscillatory (periodic/vibration-like) before decomposing it. If a segment fails this
(e.g. it's actually flat/binary), CEEMDAN isn't the right tool for it.""")
code(r"""def is_oscillatory(signal, threshold_zc=20):
    sig_centered = signal - np.mean(signal)
    zc = np.where(np.diff(np.sign(sig_centered)))[0]

    first_half, second_half = signal[:len(signal)//2], signal[len(signal)//2:]
    stationary = abs(np.mean(first_half) - np.mean(second_half)) < 0.2
    unique_vals = len(np.unique(np.round(signal, 2)))
    binary_like = unique_vals < 5

    return {'zero_crossings': len(zc), 'stationary': stationary,
            'binary_like': binary_like,
            'is_oscillatory': (len(zc) > threshold_zc) and stationary and not binary_like}

check = is_oscillatory(signal)
for k, v in check.items():
    print(f"  {k:20s}: {v}")
print("\nOSCILLATORY" if check['is_oscillatory'] else "\nNOT OSCILLATORY — review this segment before proceeding")""")

# ---------------------------------------------------------------
md("## 3. Baseline (linear detrend)\n\nSame role as before: a single common baseline so the decomposition starts from a zero-mean, trend-free signal.")
code(r"""coeffs = np.polyfit(time, signal, 1)
trend = np.polyval(coeffs, time)
detrended = signal - trend

plt.figure()
plt.plot(time, signal, alpha=0.4, label='Raw')
plt.plot(time, trend, '--', label='Trend')
plt.plot(time, detrended, label='Detrended')
plt.title('Linear Detrend Baseline')
plt.xlabel('Time (s)')
plt.legend(); plt.tight_layout(); plt.show()""")

# ---------------------------------------------------------------
md(r"""## 4. Noise-floor reference

This is the piece that fixes the SNR circularity. The noise floor is computed
**independently** of any filter/decomposition output:

- **With an OFF-segment**: Welch PSD of the OFF segment = direct measurement of
  sensor/environment noise with the machine off (no mechanical signal at all).
- **Without one (fallback)**: assume the top half of the spectrum is noise-dominated,
  take its median PSD level as a flat noise floor estimate.

Either way, `f_noise`/`psd_noise` is later interpolated onto each IMF's band to compute
that IMF's `SNR_band_dB`.""")
code(r"""def get_noise_floor(detrended_signal, fs, noise_reference_path, time_col, signal_col, high_band_frac=0.5):
    if noise_reference_path:
        ndf = pd.read_csv(noise_reference_path)
        ndf.columns = ndf.columns.str.strip()
        ncol = next((c for c in ndf.columns if 'R' in c and '/' in c), signal_col)
        nsig = ndf[ncol].values
        nsig = nsig - np.polyval(np.polyfit(ndf[time_col].values, nsig, 1), ndf[time_col].values)
        f_n, psd_n = welch(nsig, fs=fs, nperseg=min(256, len(nsig)))
        source = 'OFF-segment reference'
    else:
        f_n, psd_n = welch(detrended_signal, fs=fs, nperseg=min(256, len(detrended_signal)))
        cutoff = high_band_frac * f_n.max()
        floor_level = np.median(psd_n[f_n >= cutoff])
        psd_n = np.full_like(psd_n, floor_level)
        source = f'estimated flat floor from >{cutoff:.2f} Hz tail of this signal'
    return f_n, psd_n, source

f_noise, psd_noise, noise_source = get_noise_floor(detrended, fs, noise_reference_path, time_col, signal_col)
print("Noise floor source:", noise_source)

f_sig, psd_sig = welch(detrended, fs=fs, nperseg=min(256, len(detrended)))
plt.figure()
plt.semilogy(f_sig, psd_sig, label='Signal PSD')
plt.semilogy(f_noise, psd_noise, label='Noise floor', linestyle='--')
plt.xlabel('Frequency (Hz)'); plt.ylabel('PSD')
plt.title('Signal PSD vs Noise Floor'); plt.legend(); plt.tight_layout(); plt.show()""")

# ---------------------------------------------------------------
md(r"""## 5. CEEMDAN ensemble decomposition

CEEMDAN runs EMD multiple times on the signal + noise realizations and averages the
results, giving stable IMFs without the mode-mixing problems of plain EMD. `sum(IMFs)`
reconstructs the detrended signal exactly (checked below).

Each row in the plot is one IMF — roughly highest-frequency content first, lowest
(trend-like) content last.""")
code(r"""ceemdan = CEEMDAN(trials=ceemdan_trials)
imfs = ceemdan(detrended)
n_imfs = imfs.shape[0]
print(f"Number of IMFs: {n_imfs}")

fig, axes = plt.subplots(n_imfs, 1, figsize=(12, 1.6*n_imfs), sharex=True)
for i, ax in enumerate(axes):
    ax.plot(time, imfs[i])
    ax.set_ylabel(f'IMF {i}')
axes[-1].set_xlabel('Time (s)')
plt.suptitle('CEEMDAN Decomposition', y=1.0)
plt.tight_layout(); plt.show()

recon_err = np.max(np.abs(imfs.sum(axis=0) - detrended))
print(f"Reconstruction check: max|sum(IMFs) - detrended| = {recon_err:.2e}")""")

# ---------------------------------------------------------------
md(r"""## 6. Per-IMF (per-band) characterization

For each IMF, compute:
- **dominant_freq / centroid / band [lo, hi]**: where the IMF's energy actually lives
  (band = centroid ± spectral spread)
- **energy_fraction**: share of total decomposed energy (`var(IMF) / sum(var(all IMFs))`)
- **SNR_band_dB**: `10*log10(IMF power in its band / noise-floor power in that same band)`
  — this is the bias-free replacement for the old `estimate_snr`
- **spectral_entropy, smoothness_idx, zero_crossing_rate**: same diagnostics used in
  `Oscillatory_Filtering.ipynb`'s evaluation table""")
code(r"""def smoothness_index(s):
    return np.mean(np.diff(s, n=2)**2)

def spectral_entropy(s, fs):
    N = len(s)
    spec = np.abs(fft(s))[:N//2]
    psd = spec**2
    psd_norm = psd / (psd.sum() + 1e-12)
    return entropy(psd_norm + 1e-12)

def zero_crossing_rate(s):
    sc = s - np.mean(s)
    return len(np.where(np.diff(np.sign(sc)))[0]) / len(s)

results = []
for i, imf in enumerate(imfs):
    f_imf, psd_imf = welch(imf, fs=fs, nperseg=min(256, len(imf)))
    psd_norm = psd_imf / (psd_imf.sum() + 1e-12)
    centroid = np.sum(f_imf * psd_norm)
    spread = np.sqrt(np.sum(((f_imf - centroid)**2) * psd_norm))
    dom_f = f_imf[np.argmax(psd_imf)]

    band_lo, band_hi = max(0, centroid - spread), centroid + spread
    band_mask = (f_imf >= band_lo) & (f_imf <= band_hi)

    sig_power = np.sum(psd_imf[band_mask])
    noise_power = np.sum(np.interp(f_imf[band_mask], f_noise, psd_noise)) + 1e-15
    snr_band_db = 10 * np.log10(sig_power / noise_power)

    results.append({
        'IMF': i, 'dominant_freq_Hz': round(dom_f, 4), 'centroid_Hz': round(centroid, 4),
        'band_lo_Hz': round(band_lo, 4), 'band_hi_Hz': round(band_hi, 4),
        'energy': np.var(imf), 'SNR_band_dB': round(snr_band_db, 2),
        'spectral_entropy': round(spectral_entropy(imf, fs), 4),
        'smoothness_idx': smoothness_index(imf),
        'zero_crossing_rate': round(zero_crossing_rate(imf), 4),
    })

char_df = pd.DataFrame(results)
char_df['energy_fraction'] = round(char_df['energy'] / char_df['energy'].sum(), 4)
print(char_df.to_string(index=False))""")

# ---------------------------------------------------------------
md("## 7. Visualize per-band characterization")
code(r"""metrics = ['SNR_band_dB', 'energy_fraction', 'dominant_freq_Hz', 'spectral_entropy']
fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4))
for ax, m in zip(axes, metrics):
    ax.bar(char_df['IMF'].astype(str), char_df[m], color='steelblue')
    ax.set_title(m); ax.set_xlabel('IMF')
    if m == 'SNR_band_dB':
        ax.axhline(snr_threshold_db, color='red', linestyle='--', linewidth=1)
plt.suptitle('Per-Band Characterization'); plt.tight_layout(); plt.show()""")

# ---------------------------------------------------------------
md(r"""## 8. Select justifiable / healthy bands

An IMF/band is kept as **signal-like** if `SNR_band_dB > snr_threshold_db`, i.e. its
power in its own band exceeds the independently-measured noise floor in that same band.
Everything else is flagged noise-dominated.

Adjust `snr_threshold_db` in cell 2 if too many/few bands pass — 0 dB is a neutral
starting point (signal power == noise floor power).""")
code(r"""char_df['is_signal_band'] = char_df['SNR_band_dB'] > snr_threshold_db
print(char_df[['IMF','band_lo_Hz','band_hi_Hz','SNR_band_dB','energy_fraction','is_signal_band']].to_string(index=False))

selected = char_df.loc[char_df['is_signal_band'], 'IMF'].values
rejected = char_df.loc[~char_df['is_signal_band'], 'IMF'].values
print(f"\nSignal-like bands (kept):  {list(selected)}")
print(f"Noise-dominated (dropped): {list(rejected)}")""")

# ---------------------------------------------------------------
md(r"""## 9. Reconstruct the cleaned ensemble signal

The new ensemble output = sum of the justifiable IMFs. This is the direct replacement
for the old `f_ensemble` (SNR-weighted blend of Butterworth/Wavelet/FFT)
— but now grounded in the noise-floor reference instead of a self-referential weight.""")
code(r"""final_signal = imfs[selected].sum(axis=0) if len(selected) else imfs.sum(axis=0)

plt.figure()
plt.plot(time, signal, alpha=0.2, label='Raw', color='gray')
plt.plot(time, detrended, alpha=0.3, label='Detrended')
plt.plot(time, final_signal, label='Ensemble (selected IMFs)', linewidth=2, color='crimson')
plt.title('Final Cleaned Signal — CEEMDAN Ensemble')
plt.xlabel('Time (s)'); plt.legend(); plt.tight_layout(); plt.show()

print(f"Energy retained: {char_df.loc[char_df.IMF.isin(selected),'energy_fraction'].sum():.3f} "
      f"of total decomposed energy")""")

# ---------------------------------------------------------------
md(r"""## 10. Per-band feature extraction

Same sliding-window time + frequency feature set as `Oscillatory_Filtering.ipynb`,
applied **separately to each selected IMF/band**. Each row is tagged with `IMF` and
`band_label` so downstream analysis can compare how each frequency band behaves over
time — this is the "tell something about each frequency band" output.""")
code(r"""window_size = 10   # seconds
overlap = 5         # seconds

def sliding_windows(s, fs, window_size=10, overlap=5):
    win_len = int(window_size*fs); step = int((window_size-overlap)*fs)
    return [s[i:i+win_len] for i in range(0, len(s)-win_len, step)]

def time_features(w):
    mean, std = np.mean(w), np.std(w)
    rms = np.sqrt(np.mean(w**2))
    skew = np.mean(((w-mean)/std)**3) if std != 0 else 0
    kurt = np.mean(((w-mean)/std)**4) if std != 0 else 0
    slope = np.polyfit(range(len(w)), w, 1)[0]
    diff = np.diff(w)
    return [mean, std, rms, skew, kurt, slope, np.mean(diff), np.std(diff),
            np.max(w)-np.min(w), np.mean(np.abs(w-mean))]

def freq_features(w, fs):
    N = len(w)
    freqs = np.abs(fftfreq(N, d=1/fs))[:N//2]
    spec = np.abs(fft(w))[:N//2]
    psd = spec**2
    psd_norm = psd/(psd.sum()+1e-12)
    centroid = np.sum(freqs*psd_norm)
    spread = np.sqrt(np.sum(((freqs-centroid)**2)*psd_norm))
    cum = np.cumsum(psd_norm)
    rolloff = freqs[np.searchsorted(cum, 0.85)] if len(freqs) else 0
    return [centroid, spread, rolloff, entropy(psd_norm+1e-12), freqs[np.argmax(spec)] if len(freqs) else 0]

col_names = ['mean','std','rms','skew','kurt','slope','diff_mean','diff_std','peak_to_peak','mad',
              'spectral_centroid','spectral_spread','spectral_rolloff','spectral_entropy','dominant_freq']

all_rows = []
for imf_idx in selected:
    band_signal = imfs[imf_idx]
    windows = sliding_windows(band_signal, fs, window_size, overlap)
    row_band = char_df.loc[char_df.IMF == imf_idx].iloc[0]
    band_label = f"IMF{imf_idx}_{row_band.band_lo_Hz:.3f}-{row_band.band_hi_Hz:.3f}Hz"
    for w_idx, w in enumerate(windows):
        row = dict(zip(col_names, time_features(w) + freq_features(w, fs)))
        row.update({'IMF': imf_idx, 'band_label': band_label, 'window_idx': w_idx})
        all_rows.append(row)

feature_df = pd.DataFrame(all_rows)
print(f"Feature matrix shape: {feature_df.shape}")
print("Bands:", feature_df['band_label'].unique().tolist())
feature_df.head()""")

# ---------------------------------------------------------------
md("## 11. Per-band feature evolution\n\nQuick look at how a couple of key features evolve over time, per band.")
code(r"""fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for band, grp in feature_df.groupby('band_label'):
    axes[0].plot(grp['window_idx'], grp['rms'], label=band)
    axes[1].plot(grp['window_idx'], grp['dominant_freq'], label=band)
axes[0].set_title('RMS per window'); axes[0].set_xlabel('Window index'); axes[0].legend(fontsize=8)
axes[1].set_title('Dominant frequency per window'); axes[1].set_xlabel('Window index'); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()""")

# ---------------------------------------------------------------
md(r"""## 12. Save outputs

- `*_band_characterization.csv` — one row per IMF/band with SNR, energy fraction, band
  edges, etc. (the "what each frequency band is" summary)
- `*_band_features.csv` — per-window time+frequency features for every selected band
- `*_ensemble_signal.csv` — the reconstructed cleaned signal (sum of justifiable IMFs)

All three are tagged with `source_file` and `signal_type` for traceability across
trials/segments. Once your state-detection step is in place, also add `segment_id` /
`cycle_number` / `on_duration` columns when concatenating across segments.""")
code(r"""base = file_path.replace('.csv', '')

char_out = char_df.copy()
char_out['source_file'] = file_path.split('/')[-1]
char_out['signal_type'] = 'oscillatory'
char_out['noise_reference'] = noise_source
char_out.to_csv(base + '_band_characterization.csv', index=False)

feature_out = feature_df.copy()
feature_out['source_file'] = file_path.split('/')[-1]
feature_out['signal_type'] = 'oscillatory'
feature_out.to_csv(base + '_band_features.csv', index=False)

pd.DataFrame({'Time': time, sig_col: final_signal}).to_csv(base + '_ensemble_signal.csv', index=False)

print("Saved:")
print(" ", base + '_band_characterization.csv', char_out.shape)
print(" ", base + '_band_features.csv', feature_out.shape)
print(" ", base + '_ensemble_signal.csv')""")

nb['cells'] = cells
# Change this line at the bottom:
nbf.write(nb, 'Ensemble_Decomposition_BandExtraction.ipynb')
print("written")