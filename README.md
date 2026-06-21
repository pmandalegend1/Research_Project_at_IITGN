# Piezoresistive Sensor Data Analysis using AI / ML

## Smart Materials Lab, IIT Gandhinagar: Vibration-based predictive maintenance using piezoresistive sensors, signal processing, and machine learning.

---

<div align="center">
  <img src="https://github.com/user-attachments/assets/154a2f05-a8f0-48a8-9f50-bb968133db4e" height="140" style="height: 140px; vertical-align: middle; margin-right: 40px;" alt="IITGN Logo Header" />
  <img src="https://github.com/user-attachments/assets/aa9cbb22-48cf-49c3-8606-21af64776968" height="140" style="height: 140px; vertical-align: middle;" alt="SMLiitgn" />

  <br><br><br>

  <strong>**Project Supervisors**</strong>

  <br><br>

  <img src="https://github.com/user-attachments/assets/3a801b7d-2ea8-4440-8e17-239be02a6ab4" width="140" height="140" style="width: 140px; height: 140px; border-radius: 50%; object-fit: cover;" alt="Dr. Biswajit Saha" />
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="https://github.com/user-attachments/assets/97e784b7-b1be-4fda-818f-4b42bf236fa5" width="140" height="140" style="width: 140px; height: 140px; border-radius: 50%; object-fit: cover;" alt="Mrs. Kosha Vaishnav" />

  <br><br>

  <strong>Dr. Biswajit Saha</strong> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <strong>Mrs. Kosha Vaishnav</strong>
  <br>
Prof @ IIT GN, Chem. Engg. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Research Scholar @ IIT GN
<br>
<a href="https://scholar.google.com/citations?user=KspP2sAAAAAJ&hl=en" target="_blank" style="font-weight: bold; text-decoration: underline;">
  Google Scholar Profile
</a>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<a href="https://scholar.google.com/citations?hl=en&user=wlC_y9oAAAAJ" target="_blank" style="font-weight: bold; text-decoration: underline;">
  Google Scholar Profile</a>
</div>

---

## Introduction

Vibration analysis is a key technique in predictive maintenance for detecting faults in rotating machinery. By analyzing vibration signals, it is possible to identify anomalies such as imbalance, misalignment, or bearing defects before they lead to system failure.

This project focuses on building a machine learning pipeline for fault classification using vibration data. The workflow includes signal preprocessing, feature extraction from multiple domains, and training baseline machine learning models for classification.

---

## Tech Stack

<table>
<tr>
<td>

**Core**  
<img src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white">
<img src="https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white">
<img src="https://img.shields.io/badge/SciPy-8CAAE6?style=flat&logo=scipy&logoColor=white">

</td>
<td>

**Visualization**  
<img src="https://img.shields.io/badge/Matplotlib-3776AB?style=flat&logo=python&logoColor=white">

</td>
<td>

**ML**  
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white">

</td>
<td>

**Dev**  
<img src="https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white">

</td>
</tr>
</table>

---

## Methodology

The project follows a structured pipeline:

1. **Data Acquisition**
   - Collection of vibration signals from lab-scale machinery datasets

2. **Preprocessing**
   - Noise filtering  
   - Signal normalization  

3. **Feature Extraction**
   - Time-domain features (mean, RMS, variance, etc.)  
   - Frequency-domain features (FFT-based analysis)  

4. **Model Training**
   - Classical ML models (e.g., SVM, Random Forest)  

5. **Evaluation**
   - Accuracy  
   - Confusion Matrix  
   - Performance comparison  

---
## Repository Structure

```
Research_Project_at_IITGN/
│
├── data/
│   ├── raw/             # Raw vibration signals
│   └── processed/       # Cleaned and preprocessed data
│
├── notebooks/           # Jupyter notebooks for experiments
│
├── src/                 # Core pipeline code
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── models.py
│   └── evaluation.py
│
├── results/             # Plots, outputs, metrics
│
├── references/          # Research papers and resources
│
├── notes/               # Personal notes and observations
│
├── requirements.txt
├── .gitignore
└── README.md
```

**Most Relevant Reference:**
*Lab-Scale Vibration Analysis Dataset and Baseline Methods for Machinery Fault Diagnosis with Machine Learning* - [Springer](https://link.springer.com/article/10.1007/s42417-023-00959-9)
---

## Overall Process Flow

```
INCOMING RAW DATA
      ↓
SIMPLE EDA
      ↓
DATA CLEANING & STUDIES
(most important step here)
      ↓
EDA FOR ML
      ↓
FEATURE EXTRACTION
      ↓
MODEL TRAINING
      ↓
MODEL OUTPUT & FIXING
```

![Process Flow Overview](https://github.com/user-attachments/assets/dcbfa169-3bd2-49ad-92cf-7a4f12d97af8)

---

## STEP 1 - Exploratory Data Analysis (EDA)

Initial preview of the data. Provides insights into how to clean the data for vibrational analysis.

### EDA Checklist

| # | Step |
|---|------|
| 1 | Import and read file based on extension |
| 2 | File overview |
| 3 | Column descriptions |
| 4 | Check missing values + imputation options |
| 5 | Swap / rename / reorder / sort columns |
| 6 | Check unique values per column |
| 7 | Correlation matrix |
| 8 | Basic plot formats |
| 9 | Outlier detection via boxplots |

---

## STEP 2 - Data Cleaning (Signal Processing)

After EDA, raw signals (in time + resistance format) are processed to remove noise.

### Pipeline

#### 1. Normalization of Resistance

Different machinery have different baseline resistance $R_0$, so values are normalized:

$$\frac{\Delta R}{R_0} = \text{Gauge Factor} \times \varepsilon(t), \quad \text{where } \varepsilon(t) = A\sin(2\pi f t + \phi)$$

#### 2. Detrend for Removing Drift

Bandpass filters assume **stationary** input. Any drift is removed by subtracting the computed trend from the relative resistance signal.

#### 3. Bandpass Filtering

Restricts signal bandwidth strictly to the cyclical event's frequency domain, eliminating out-of-band noise. Acts as a final polish for the signal.

*Proof: Digital Butterworth Bandpass Filter*

#### 4. Savitzky-Golay (SavGol) Filter

Approximates the underlying signal using a **low-order polynomial** within a moving time window. Requires **uniformly spaced** data points.

| Property | Detail |
|---|---|
| Preserves | Low-frequency baseline |
| Removes | High-frequency noise |
| Assumes | Stationarity, continuity, oscillatory nature |
| Noise model | Additive, zero-mean, high-frequency |

<table>
<tr>
<td width="50%">

**Before Filtering**

![Before Filtering](https://github.com/user-attachments/assets/d0af4e94-7753-47a2-b6f3-32e61de09616)

</td>
<td width="50%">

**After SavGol + Bandpass**

![After Filtering](https://github.com/user-attachments/assets/26e722ae-8ce1-4368-9988-53e03d6e5aa1)

</td>
</tr>
</table>

---

## STEP 3 - Case Handling (Signal Characterization)

Trial data was a mix of **manual vibrations**, **centrifuge**, and **mobile haptic sensor** vibrations, each with different signal characteristics requiring unique treatment.

![Signal Characterization Overview](https://github.com/user-attachments/assets/70256f53-11ff-4948-9038-1068e26a2878)

### Signal Types and Recommended Filters

#### Type 1 - General Oscillatory Signals

**Method:** Normalize -> Detrend -> Bandpass -> SavGol

*Proof: Digital Butterworth Bandpass Filter*

#### Type 2 - Binary / Switching Signals

**Method:** Median filtering + Event extraction

No bandpass or detrending applied.

#### Type 3 - Step Signals (Linear or Non-linear)

**Method:** SavGol filtering

![Step Signal Example](https://github.com/user-attachments/assets/322ca86a-faf8-4b7d-a611-41804aaf67aa)

Global detrending is **mathematically invalid** for step signals. Bandpass filters also **fail** here since they require AC-like (oscillatory) input.

*Proved by: Linear Detrending Distortion Proof & Bandpass/High-Pass Filter Decay Proof*

### FFT Filtering

The **Fast Fourier Transform (FFT)** is the most widely used filter for signal processing applications, converting time-domain signals into frequency-domain components.

Key principles:
- Any periodic signal = sum of sine and cosine waves (Fourier basis)
- Digitizes signal $x$ into $N$ samples with time interval $\Delta t$
- Computes amplitude + phase coefficients for each frequency component
- Combines components to reconstruct the original signal

![FFT Example](https://github.com/user-attachments/assets/49e5edcc-deca-4e9b-a208-c0fc83e25c0d)

---

## Validation from Literature

| Paper | Preprocessing Pipeline |
|---|---|
| *Springer - Lab-Scale Vibration Analysis* | FFT -> Filtering -> Normalization |
| *Nature - UAV Paper* | Bandpass Filtering -> Windowing |

**Key Takeaway:** Every dataset is unique, there is no universal filter. The goal is to **preserve maximum healthy signal** while removing irrelevant noise. Choose filters that fit the physics of your data.

---

It is not feasible to directly implement any paper's filtering method for our purpose. Different filtering techniques, combinations, and newer developments are modelled here to arrive at the filter that leaves the most healthy signal for downstream ML use. A healthy signal in itself solves problems that would otherwise need work later. The filters used aim for minimal noise and the cleanest interpretable signal.

For oscillatory type signals, three filters are tested:

1. Butterworth Filter
2. Wavelet Denoising (db4)
3. FFT-based Filter

An ensemble of these three filters is further explored, referred to as **SCAEF** (Signal Characterization and Ensemble Filter).

**Result:** The ensemble performed at a mid level with none of the individual features performing worse than the baseline. It learns the best of every filter and applies it to the final output. Where a single filter would have some feature performing worst, the ensemble covers up the weaknesses of each individual filter, contributing to a relatively healthier signal than what any single filter alone would produce.

---

## STEP 2b - Custom Signal-Based Filtering (Oscillatory Signals)

When a signal is confirmed oscillatory and stationary, a dedicated 4-filter pipeline is applied. Each filter targets a different noise profile and is evaluated before a final ensemble decision is made.

### Filters Applied

| # | Filter | Core Advantage |
|---|--------|----------------|
| 1 | **Butterworth Bandpass** | Better band isolation, minimal noise leakage at cutoffs |
| 2 | **Wavelet Denoising (db4)** | Reduces structural distortion caused by high-freq noise |
| 3 | **FFT-based Ideal Bandpass** | Hard frequency masking, zero phase shift |
| 4 | **Ensemble / SCAEF (SNR-weighted)** | Data-driven blend of all three, cancels individual flaws |

**Evaluation Metrics:** SNR, Smoothness Index, Spectral Entropy, Peak Count

---

### Pre-step: Signal Classification and Linear Detrending

<img width="1391" height="787" alt="Signal Classification and Linear Detrending" src="https://github.com/user-attachments/assets/fe299226-2daa-4995-b2bc-96d7b00723b6" />

Before any filter is applied, the incoming signal is re-checked for stationarity and oscillatory behavior, since outlier removal in earlier steps can alter signal character. A linear detrend is then applied to establish the clean baseline from which all four filters operate.

---

### Filter 1 - Butterworth Bandpass

<img width="1375" height="784" alt="Butterworth Bandpass Filter" src="https://github.com/user-attachments/assets/371a3c93-ecdd-49d0-b0d0-4c77f841f479" />

The Butterworth filter passes a target frequency band with maximum flatness, meaning no ripple in the passband. It operates in two phases.

**Frequency Domain** - Isolates the band using its transfer function:

$$|H(j\omega)| = \frac{1}{\sqrt{1 + \left(\frac{\omega^2 - \omega_0^2}{\omega \cdot B}\right)^{2n}}}$$

where $B = \omega_H - \omega_L$ and $\omega_0 = \sqrt{\omega_L \cdot \omega_H}$.

**Time Domain** - Applied via a difference equation running forward and backward (`filtfilt`) to achieve zero-phase distortion. The double-pass effectively doubles the filter order to $2n$, sharpening the roll-off without introducing lag.

---

### Filter 2 - Wavelet Denoising (db4)

<img width="1355" height="775" alt="Wavelet Denoising db4" src="https://github.com/user-attachments/assets/505c7bba-814d-4fd5-b534-d3bee6642235" />

Where Butterworth works in frequency space, wavelets operate in time-frequency space, making them sensitive to transient and non-stationary bursts of noise that a bandpass would miss.

**Decomposition:**

$$C = \psi(x[t]) = \{A_L, D_L, D_{L-1}, \ldots, D_1\}$$

The signal is split into approximation coefficients $A_L$ (low-freq structure) and detail coefficients $D_j$ (high-freq noise candidates) using the Daubechies-4 mother wavelet up to level 6.

**Thresholding and Reconstruction:**

$$\lambda = \sigma\sqrt{2\ln N}, \quad \sigma = \frac{\text{median}(|D_1|)}{0.6745}$$

Noise level $\sigma$ is estimated via MAD of the finest detail layer. Soft thresholding shrinks noisy coefficients toward zero, and an Inverse DWT reconstructs the cleaned signal.

---

### Filter 3 - FFT Ideal Bandpass

<img width="1386" height="775" alt="FFT Ideal Bandpass" src="https://github.com/user-attachments/assets/50195653-27de-42ff-8e32-2c0848d34f6d" />

The FFT filter converts the signal to frequency space, zeros out everything outside the target band using a binary mask, and converts back via IFFT. No transition bands, no roll-off gradients.

The result is a clean reconstruction with zero time delay. The trade-off is Gibbs phenomenon, ringing artifacts at sharp spectral edges, which is why this filter is not used alone.

---

### Concept: Why an Ensemble Filter

<img width="1351" height="782" alt="Ensemble Filter Concept" src="https://github.com/user-attachments/assets/5790ebca-dbb4-4a7c-81e0-a48ddeae0491" />

Each filter carries a structural weakness. Butterworth introduces subtle amplitude roll-off near cutoffs. Wavelet denoising can over-smooth fine periodic detail. FFT hard masking causes ringing at transition edges. Using any single filter means inheriting its failure mode alongside its strengths.

The ensemble treats filter selection as an optimization problem solved at runtime rather than at design time. It measures which filter is performing best on the current data and weights the blend accordingly.

> *Theoretical grounding: Atkinson et al., Sensors and Actuators A: Physical, 1994 - multi-channel signal averaging for noise cancellation in piezoresistive sensors.*
> [View Paper](https://www.sciencedirect.com/science/article/abs/pii/0924424794800634)

---

### Ensemble Filter - Math and Fusion

<img width="1342" height="784" alt="Ensemble Filter Math" src="https://github.com/user-attachments/assets/e4df0b1c-8224-485b-8e83-b3cf6410a4f2" />

**Step 1 - Score each filter by SNR:**

$$\text{SNR}_{\text{dB}} = 10\log_{10}\left(\frac{\frac{1}{N}\sum y[n]^2}{\frac{1}{N}\sum(x[n]-y[n])^2 + \epsilon}\right)$$

A higher SNR means the filter retained more signal while removing more noise. The $\epsilon$ term prevents division-by-zero.

**Step 2 - Compute normalized weights and fuse:**

$$w_i = \frac{\max(0,\, \text{SNR}_i)}{\sum_j \max(0,\, \text{SNR}_j)}, \qquad \hat{x}[n] = \sum_i w_i\, y_i[n]$$

Filters with negative SNR are automatically zeroed out. The output is a SNR-proportional weighted average across all three filters.

---

### Filter Evaluation Results

<img width="1281" height="769" alt="Filter Evaluation Metrics" src="https://github.com/user-attachments/assets/f25db52c-91e8-47da-a145-100006f9fe79" />

| Filter | SNR (dB) | Smoothness Idx | Spectral Entropy | Peak Count |
|--------|----------|----------------|-----------------|------------|
| Butterworth | 7.715 | 0.000013 | 5.6457 | 182 |
| Wavelet db4 | 1.136 | 0.000007 | 5.3953 | 104 |
| FFT Bandpass | 7.772 | 0.000016 | 5.6716 | 189 |
| **Ensemble** | **7.866** | **0.000013** | **5.6455** | **178** |

The Ensemble leads on SNR while staying balanced across all other metrics. No individual filter performed worse than the detrended baseline. Wavelet scores the lowest smoothness index but at the cost of a significantly lower SNR, meaning it over-smooths signal content alongside noise. The Ensemble compensates by reducing Wavelet's weight contribution automatically.

> **Superseded:** the SNR-weighted blend above (SCAEF) was dropped after a flaw was found in its scoring metric. See STEP 2c below.

---

## STEP 2c - Ensemble Signal Decomposition (CEEMDAN)

### Why SCAEF Was Dropped

`estimate_snr` defined signal power as `mean(filtered^2)` and noise power as `mean((raw - filtered)^2)`. That ratio measures power retained over power removed, so a filter that changes the input the least automatically scores the highest SNR and dominates the blend, regardless of whether what it removed was real noise. The metric is self-referential rather than a true SNR, since it is computed entirely from the filter's own input and output with no independent reference for what noise actually looks like.

### New Approach

CEEMDAN (Complete Ensemble Empirical Mode Decomposition with Adaptive Noise) decomposes the signal into a stack of **Intrinsic Mode Functions (IMFs)**. Each IMF occupies its own frequency band, and the sum of all IMFs reconstructs the original signal exactly. Running EMD multiple times on noise-perturbed copies of the signal and averaging the result is itself an ensemble method in the literature, so the term carries over from SCAEF while the circular SNR weighting is removed.

Each IMF is then scored against a **noise-floor reference computed independently of the decomposition**:

| Noise Floor Source | When Used | Method |
|---|---|---|
| OFF-segment reference | Machine-off sensor data available for the same trial | Welch PSD of the OFF-segment signal |
| Estimated flat floor (fallback) | No OFF-segment available yet | Median PSD of the top half of this signal's own spectrum, held flat |

Bands with `SNR_band_dB` above a threshold are flagged as justifiable signal content; the rest are flagged noise-dominated. The cleaned output is the sum of the justifiable bands only, grounded in an external noise reference rather than in how much each filter changed the raw trace.

**Scope:** this step covers decomposition, per-band characterization, and per-band feature extraction only. No ML or prediction happens here. It runs once per ON-segment, after the case-handling step confirms the segment is oscillatory.

---

### Pipeline

| # | Stage | Output |
|---|-------|--------|
| 1 | Oscillatory sanity check | Confirms segment is periodic and stationary before decomposing |
| 2 | Linear detrend | Zero-mean, trend-free baseline for CEEMDAN to operate on |
| 3 | Noise-floor reference | Welch PSD from OFF-segment or estimated flat floor |
| 4 | CEEMDAN decomposition | Signal split into IMFs, `sum(IMFs) = detrended signal` |
| 5 | Per-IMF characterization | Dominant frequency, band edges, SNR vs noise floor, energy fraction |
| 6 | Band selection | Keep IMFs with `SNR_band_dB > threshold`, drop the rest |
| 7 | Ensemble reconstruction | Sum of kept IMFs = final cleaned signal |
| 8 | Per-band feature extraction | Sliding-window time + frequency features, computed separately per kept band |

---

### Example Run - Trial 3 (Centrifuge)

<img width="1189" height="390" alt="01_linear_detrend_baseline" src="https://github.com/user-attachments/assets/da8bc497-e88a-42e8-88ca-1554b0dd5744" />

Signal loaded at 10.00 Hz sampling rate (2997 samples, 299.60 s duration, 5.00 Hz Nyquist). The oscillatory check passed: 481 zero crossings, stationary mean, not binary-like.

#### Noise Floor
<img width="1189" height="390" alt="02_signal_psd_vs_noise_floor" src="https://github.com/user-attachments/assets/26d86019-5114-4a37-8fd5-aab0d5246772" />

No OFF-segment was available for this trial, so the fallback floor was used: a flat estimate from the median PSD above 2.50 Hz.

#### CEEMDAN Decomposition

<img width="1181" height="1605" alt="03_ceemdan_decomposition" src="https://github.com/user-attachments/assets/b894b68c-179f-4c9f-a205-61ff309c31bd" />

CEEMDAN (50 trials) split the detrended signal into 10 IMFs. Reconstruction error between `sum(IMFs)` and the detrended signal was on the order of $10^{-17}$, confirming an exact decomposition.

#### Per-Band Characterization

<img width="1590" height="396" alt="04_per_band_characterization_bars" src="https://github.com/user-attachments/assets/61285d67-9688-4683-ac7d-8d86f8ca46aa" />

| IMF | Band (Hz) | SNR (dB) | Energy Fraction | Spectral Entropy | Signal Band |
|---|---|---|---|---|---|
| 0 | 1.357 - 3.639 | 2.38 | 0.1240 | 6.7593 | Yes |
| 1 | 0.603 - 1.457 | 9.82 | 0.2464 | 5.8396 | Yes |
| 2 | 0.364 - 0.801 | 12.28 | 0.2193 | 5.1526 | Yes |
| 3 | 0.170 - 0.371 | 14.67 | 0.1775 | 4.2941 | Yes |
| 4 | 0.070 - 0.198 | 13.95 | 0.1003 | 3.8512 | Yes |
| 5 | 0.034 - 0.105 | 15.76 | 0.0903 | 3.3048 | Yes |
| 6 | 0.020 - 0.062 | 11.65 | 0.0297 | 2.4629 | Yes |
| 7 | 0.022 - 0.055 | 2.68 | 0.0106 | 0.8567 | Yes |
| 8 | 0.029 - 0.052 | -16.04 | 0.0016 | 1.7076 | No |
| 9 | 0.031 - 0.051 | -32.09 | 0.0003 | 0.5117 | No |

`snr_threshold_db = 0.0`, the neutral point where signal power in a band equals noise-floor power in that same band. IMF 8 and IMF 9 fall well below the floor and are dropped; the remaining eight IMFs together account for over 99 percent of decomposed energy.

#### Reconstructed Ensemble Signal

<img width="1189" height="390" alt="05_final_cleaned_signal_ensemble" src="https://github.com/user-attachments/assets/f5a49aa1-5627-467c-b143-83185a4f1727" />

The cleaned signal is the sum of IMF 0 through IMF 7. Energy retained after dropping IMF 8 and IMF 9 was 0.998 of total decomposed energy, meaning the rejected bands carried almost no signal power.

#### Per-Band Feature Extraction

<img width="1389" height="390" alt="06_per_band_feature_evolution" src="https://github.com/user-attachments/assets/78a7f2fd-aa8b-42d5-8447-c3208af5b6ff" />

The same sliding-window time and frequency feature set from STEP 4 is applied separately to each of the eight kept IMFs, using a 10 second window with 5 second overlap. For this trial that produced a feature matrix of 464 rows by 18 columns across the eight bands listed below.

| Band Label | Frequency Range (Hz) |
|---|---|
| IMF0 | 1.357 - 3.639 |
| IMF1 | 0.603 - 1.457 |
| IMF2 | 0.364 - 0.801 |
| IMF3 | 0.170 - 0.371 |
| IMF4 | 0.070 - 0.198 |
| IMF5 | 0.034 - 0.105 |
| IMF6 | 0.020 - 0.062 |
| IMF7 | 0.022 - 0.055 |

Each row carries an `IMF` and `band_label` tag, so downstream analysis can compare how a given feature, such as RMS or dominant frequency, evolves over time within a single frequency band, or compare the same window across bands.

---

### Outputs Saved Per Run

| File | Contents |
|---|---|
| `*_band_characterization.csv` | One row per IMF: SNR, energy fraction, band edges, entropy, smoothness, source file, signal type, noise reference used |
| `*_band_features.csv` | Per-window time and frequency features for every kept band |
| `*_ensemble_signal.csv` | The reconstructed cleaned signal, sum of kept IMFs |

All three carry `source_file` and `signal_type` columns for traceability across trials and segments. Once the state-detection step is in place, `segment_id`, `cycle_number`, and `on_duration` columns are to be added when concatenating across segments.

---

## STEP 4 - Feature Extraction (Sliding Window)

<img width="1392" height="790" alt="Feature Extraction Window Size Comparison" src="https://github.com/user-attachments/assets/c8b18a27-ca68-4c17-9999-d93d5c00724b" />

Features are extracted from the cleaned ensemble signal using a sliding window approach, treating each window as a local snapshot of machine behavior.

**Features extracted per window:** Mean, Std, RMS, Skew, Kurtosis, Slope, Diff Mean, Diff Std, Peak-to-Peak

### Window Configuration

| Parameter | Small Window (size=5, overlap=1) | Larger Window (size=10, overlap=5) |
|---|---|---|
| Time Resolution | High, captures rapid changes | Moderate, smoother trends |
| Feature Noise | Higher variance per window | More stable, averaged features |
| Window Count | More windows (~75) | Fewer windows (~55) |
| Best for | Transient / impulsive faults | Sustained / periodic faults |

Window size and overlap are tunable based on the expected fault frequency and available signal length. Larger overlap increases window count without collecting new data, which is useful for small datasets.

---

<div align="center">
  <sub>Research Project at IIT Gandhinagar · Private Repository</sub>
</div>
