# Piezoresistive Sensor Data Analysis using AI / ML

## Smart Materials Lab, IIT Gandhinagar: Vibration-based predictive maintenance using piezoresistive sensors, signal processing, and machine learning.

---

<div align="center">
  <img src="https://github.com/user-attachments/assets/154a2f05-a8f0-48a8-9f50-bb968133db4e" height="140" style="height: 140px; vertical-align: middle; margin-right: 40px;" alt="IITGN Logo Header" />
  <img src="https://github.com/user-attachments/assets/aa9cbb22-48cf-49c3-8606-21af64776968" height="140" style="height: 140px; vertical-align: middle;" alt="SMLiitgn" />

  <br><br><br>

  <strong>Project Supervisors</strong>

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
│   ├── models.py          # (in progress)
│   └── evaluation.py      # (in progress)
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

### The Math Behind CEEMDAN, Step by Step

<img width="1332" height="742" alt="image" src="https://github.com/user-attachments/assets/ae2b1d4e-58e2-49de-9b2d-77c4bcedf286" />

#### What an IMF actually is

An Intrinsic Mode Function is one clean oscillation extracted from the signal. At every point in time it has a single local frequency, no smaller wiggles riding inside it, and its peaks and troughs sit roughly symmetric around zero. A raw vibration signal is rarely one clean oscillation, it is several real physical oscillations stacked on top of each other plus noise. CEEMDAN's job is to peel that stack apart into its individual layers so each layer can be judged on its own.

#### Process flow, in plain terms

1. Take the detrended signal.
2. Make many noisy copies of it, each with a different random noise pattern added.
3. Run standard EMD on every copy, but only keep the first oscillation pulled out of each one.
4. Average all those first oscillations together. That average is IMF 1.
5. Subtract IMF 1 from the signal. What is left is the residue.
6. To get IMF 2, repeat the same averaging trick, but this time the noise added is itself passed through one round of EMD first, so it only disturbs the frequency range still left in the residue.
7. Keep repeating, each time peeling off one IMF and updating the residue, until what remains barely oscillates at all. That last leftover is the trend.
8. Add every IMF and the trend back together and you get the original signal back exactly.

#### Formula 1 - Building the first IMF

$$\text{IMF}_1(t) = \frac{1}{I}\sum_{i=1}^{I} E_1\left(x(t) + \varepsilon_0 w^i(t)\right)$$

$E_1(\cdot)$ means "run EMD and give me its first mode." $w^i(t)$ is one random noise realization, $I$ of these are generated (this is the NR, number of realizations, mentioned later). $\varepsilon_0$ controls how loud that noise is.

Why this works: a single noisy copy can have its sifting process get fooled by a random bump and mistake it for a real extremum. But across many independent noisy copies, those random bumps land in different places every time. Averaging cancels them out, while the real oscillation in the signal stays in the same place in every copy, so it survives the average. That is what stops the decomposition from chasing noise as if it were signal.

#### Formula 2 - The residue

$$r_1(t) = x(t) - \text{IMF}_1(t)$$

Whatever is left after removing the first oscillation becomes the input for the next round.

<img width="1330" height="745" alt="image" src="https://github.com/user-attachments/assets/16428d93-8a81-4f91-93f5-7d7e5350aa68" />

#### Formula 3 - Every IMF after the first

$$\text{IMF}_{k+1}(t) = \frac{1}{I}\sum_{i=1}^{I} E_k\left(r_k(t) + \varepsilon_k E_k(w^i(t))\right)$$

This is the part that actually separates CEEMDAN from plain noise-assisted EMD. Notice the noise term is not raw $w^i(t)$ anymore, it is $E_k(w^i(t))$, the noise after being passed through the same EMD stage. That forces the injected noise to live in the same frequency neighborhood that the current residue still occupies. If you kept adding raw broadband noise at every stage instead, you would drag high frequency disturbance into IMFs that should only contain low frequency content, which is exactly the mode mixing problem this method exists to avoid.

$$r_{k+1}(t) = r_k(t) - \text{IMF}_{k+1}(t)$$

#### Formula 4 - Termination and exact reconstruction

The loop stops once the residue has too few peaks and troughs left to fit a meaningful envelope around, usually meaning it has flattened into a slow trend.

$$x(t) = \sum_{k=1}^{K} \text{IMF}_k(t) + r_K(t)$$

Because every step was a plain subtraction, adding everything back gives the original signal back with no approximation error, only floating point rounding. That is the lossless check used in the pipeline (the $10^{-17}$ reconstruction error mentioned in the Trial 3 run).

<img width="1327" height="748" alt="image" src="https://github.com/user-attachments/assets/1bed1275-93f8-4ab0-923c-ed1692553bd3" />

#### Formula 5 - The independent noise floor

Before any IMF can be judged, you need a reference for what "just noise" looks like that has nothing to do with the filter itself. Welch's method gives that.

$$P_m(f) = \frac{1}{LU}\left|\sum_{n=0}^{L-1} x_m[n]\,v[n]\,e^{-j2\pi fn}\right|^2,\qquad U = \frac{1}{L}\sum_{n=0}^{L-1}|v[n]|^2$$

$$S_{\text{noise}}(f) = \frac{1}{M}\sum_{m=1}^{M} P_m(f)$$

A single FFT of one chunk of noise is a noisy, jumpy estimate of the true noise spectrum. Welch's method chops the OFF segment into many overlapping windows, computes a periodogram for each, and averages them. Averaging many noisy estimates of the same underlying quantity brings the variance down, leaving a smooth, trustworthy curve for what background noise power looks like at every frequency.

#### Formula 6 - Scoring each IMF against that floor

$$\text{SNR}_{\text{band},k} = 10\log_{10}\left(\frac{\int_{f_L}^{f_H} S_{\text{IMF}_k}(f)\,df}{\int_{f_L}^{f_H} S_{\text{noise}}(f)\,df}\right)$$

$$\gamma_k = \begin{cases}1 & \text{SNR}_{\text{band},k} > 0\text{ dB}\\0 & \text{otherwise}\end{cases}, \qquad \hat{x}(t)=\sum_k \gamma_k\,\text{IMF}_k(t)$$

Each IMF's own power, integrated only across the band it actually occupies, gets compared to how much power the independent noise floor has in that exact same band. If an IMF is mostly electronic hiss or sensor drift, its power will sit at or below what the noise floor predicts for that range, giving an SNR at or below 0 dB, and it gets dropped. This cannot be gamed by an inactive filter the way `estimate_snr` could, because the denominator here comes from a completely separate measurement, not from comparing the filter's output to its own input.

#### Where this departs from the reference paper

The CEEMDAN-CC paper this is built on screens IMFs using Pearson correlation against a reference signal, the clean waveform for simulated data, or the raw noisy signal as a stand in when no clean reference exists. That works for combustion pressure traces where a synthetic ground truth signal can be built.

There is no equivalent clean reference for the piezoresistive trial data here, and using the raw noisy signal as its own reference brings back a version of the same self referencing problem SCAEF had. That is the reason this pipeline grounds IMF selection in a noise floor (OFF segment Welch PSD, or a high frequency fallback) instead of correlation. It keeps the same core decomposition the paper validates, but swaps the screening rule for one that does not need a clean reference signal to exist.

#### Why NR was set to 50, not 100

The reference paper tested NR = 50, 100, and 200 realizations and found that going from 50 to 200 barely moved the output SNR, RMSE, or PRD in a statistically meaningful way, while computation time roughly quadrupled. They settled on 100 as a balance point. Given that even their own data showed 50 realizations were not significantly worse on accuracy, using 50 here for faster iteration during pipeline development is a reasonable call, not a shortcut that sacrifices much.

#### SCAEF vs CEEMDAN, side by side

| | SCAEF | CEEMDAN |
|---|---|---|
| Noise reference | None, compares filter output to its own input | Independent, from OFF segment or high frequency floor |
| Frequency bands | Fixed by filter design (cutoffs you choose) | Found from the signal's own physical oscillations |
| Can be gamed by doing nothing | Yes, inactivity scores highest | No, an unchanged band still gets compared to the floor |
| Mode mixing | Not applicable, not a decomposition method | Actively countered by shaping injected noise through $E_k$ |
| Output | One blended signal | A set of physically separable frequency bands, each independently usable downstream |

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

<!-- IMAGE 1: 01_linear_detrend_baseline.png -->
<img width="" height="" alt="Linear Detrend Baseline" src="" />

Signal loaded at 10.00 Hz sampling rate (2997 samples, 299.60 s duration, 5.00 Hz Nyquist). The oscillatory check passed: 481 zero crossings, stationary mean, not binary-like.

#### Noise Floor

<!-- IMAGE 2: 02_signal_psd_vs_noise_floor.png -->
<img width="" height="" alt="Signal PSD vs Noise Floor" src="" />

No OFF-segment was available for this trial, so the fallback floor was used: a flat estimate from the median PSD above 2.50 Hz.

#### CEEMDAN Decomposition

<!-- IMAGE 3: 03_ceemdan_decomposition.png -->
<img width="" height="" alt="CEEMDAN Decomposition - all IMFs" src="" />

CEEMDAN (50 trials) split the detrended signal into 10 IMFs. Reconstruction error between `sum(IMFs)` and the detrended signal was on the order of $10^{-17}$, confirming an exact decomposition.

#### Per-Band Characterization

<!-- IMAGE 4: 04_per_band_characterization_bars.png -->
<img width="" height="" alt="Per-Band Characterization bar charts" src="" />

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

<!-- IMAGE 5: 05_final_cleaned_signal_ensemble.png -->
<img width="" height="" alt="Final cleaned signal - CEEMDAN ensemble" src="" />

The cleaned signal is the sum of IMF 0 through IMF 7. Energy retained after dropping IMF 8 and IMF 9 was 0.998 of total decomposed energy, meaning the rejected bands carried almost no signal power.

#### Per-Band Feature Extraction

<!-- IMAGE 6: 06_per_band_feature_evolution.png -->
<img width="" height="" alt="Per-band feature evolution - RMS and dominant frequency" src="" />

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

CEEMDAN is currently the active cleaning method for oscillatory signals and feeds directly into the per-band feature extraction in STEP 4.

---

## STEP 3 - Case Handling (Signal Characterization)

Trial data was a mix of **manual vibrations**, **centrifuge**, and **mobile haptic sensor** vibrations, each with different signal characteristics requiring unique treatment.

![Signal Characterization Overview](https://github.com/user-attachments/assets/70256f53-11ff-4948-9038-1068e26a2878)

### Signal Types and Recommended Filters

#### Type 1 - General Oscillatory Signals

**Method:** Normalize -> Detrend -> Bandpass -> CEEMDAN Ensemble

For stationary oscillatory signals, the full STEP 2b/2c pipeline applies. SCAEF (the SNR-weighted blend of Butterworth, Wavelet, and FFT) was the original approach here but was superseded by CEEMDAN after a flaw was found in its self-referential SNR metric.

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

It is not feasible to directly implement any paper's filtering method for our purpose. Different filtering techniques, combinations, and newer developments are modelled here to arrive at the filter that leaves the most healthy signal for downstream ML use. A healthy signal in itself solves problems that would otherwise need work later. The filters used aim for minimal noise and the cleanest interpretable signal.

For oscillatory type signals, three filters were tested — Butterworth, Wavelet Denoising (db4), and FFT-based — before being replaced by CEEMDAN, which avoids the self-referential SNR problem that affected the earlier ensemble (SCAEF).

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

> **Status:** Steps 1–4 are documented above. EDA for ML, Model Training, and Evaluation are in progress and will be added as the pipeline develops.

---

<div align="center">
  <sub>Research Project at IIT Gandhinagar · Private Repository</sub>
</div>
