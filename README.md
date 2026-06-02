# Piezoresistive Sensor Data Analysis using AI / ML

**Smart Materials Lab, IIT Gandhinagar** 
Vibration-based predictive maintenance using piezoresistive sensors, signal processing, and machine learning.
---
Supervisor - Dr. Biswajit Saha, Mrs. Kosha Navnit Vaishnav
---

## Introduction

Vibration analysis evaluates the vibration characteristics of a machine or structure. Among predictive maintenance techniques, including oil analysis, infrared thermography and sound pattern analysis, **vibration analysis** stands out for its ability to identify machine faults before they escalate into unscheduled downtime.

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3776AB?style=flat&logo=python&logoColor=white)

**Most Relevant Reference:**
*Lab-Scale Vibration Analysis Dataset and Baseline Methods for Machinery Fault Diagnosis with Machine Learning* - [Springer](https://link.springer.com/article/10.1007/s42417-023-00959-9)

---

## Repository Structure

```
Research_Project_at_IITGN/
├── NOTEBOOKS/              # Jupyter notebooks for each pipeline stage
├── NOTES/                  # Research notes and documentation
├── RAW SIGNALS PLOTS/      # Visualizations of raw sensor data
├── REFERENCES/             # Paper references and citations
├── .gitignore
└── README.md
```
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
<img width="1336" height="737" alt="image" src="https://github.com/user-attachments/assets/dcbfa169-3bd2-49ad-92cf-7a4f12d97af8" />
---

## STEP 1 - Exploratory Data Analysis (EDA)

- Initial preview of the data. Provides insights into how to clean the data for vibrational analysis.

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

#### 2. Detrend for removing drift

Bandpass filters assume **stationary** input. Any drift is removed by subtracting the computed trend from the relative resistance signal.

#### 3. Bandpass Filtering

- Restricts signal bandwidth strictly to the cyclical event's frequency domain — eliminates out-of-band noise. Acts as a final polish for the signal.
- *Proof: Digital Butterworth Bandpass Filter*

#### 4. Savitzky-Golay (SavGol) Filter

- Approximates the underlying signal using a **low-order polynomial** within a moving time window.
- Requires **uniformly spaced** data points.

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

Trial data was a mix of **manual vibrations**, **centrifuge**, and **mobile haptic sensor** vibrations — each with different signal characteristics requiring unique treatment.

![Signal Characterization Overview](https://github.com/user-attachments/assets/70256f53-11ff-4948-9038-1068e26a2878)

---

### Signal Types & Recommended Filters

#### Type 1 - General Oscillatory Signals
**Method:** Normalize → Detrend → Bandpass → SavGol
- Proof: Digital Butterworth Bandpass Filter*

---

#### Type 2 - Binary / Switching Signals
**Method:** Median filtering + Event extraction
- No bandpass or detrending

---

#### Type 3 - Step Signals (Linear or Non-linear)
**Method:** SavGol filtering

![Step Signal Example](https://github.com/user-attachments/assets/322ca86a-faf8-4b7d-a611-41804aaf67aa)

- Global detrending is **mathematically invalid** for step signals. Bandpass filters also **fail** here since they require AC-like (oscillatory) input.
- *Proved by: Linear Detrending Distortion Proof & Bandpass/High-Pass Filter Decay Proof*

---

### FFT Filtering

The **Fast Fourier Transform (FFT)** is the most widely used filter for signal processing applications, converting time-domain signals into frequency-domain components.

**Key principles:**
- Any periodic signal = sum of sine and cosine waves (Fourier basis)
- Digitizes signal $x$ into $N$ samples with time interval $\Delta t$
- Computes amplitude + phase coefficients for each frequency component
- Combines components to reconstruct the original signal

![FFT Example](https://github.com/user-attachments/assets/49e5edcc-deca-4e9b-a208-c0fc83e25c0d)

---

## Validation from Literature

| Paper | Preprocessing Pipeline |
|---|---|
| *Springer - Lab-Scale Vibration Analysis* | FFT → Filtering → Normalization |
| *Nature - UAV Paper* | Bandpass Filtering → Windowing |

-  **Key Takeaway:** Every dataset is unique, there's no universal filter. The goal is to **preserve maximum healthy signal** while removing irrelevant noise. Choose filters that fit the physics of your data.

---

We clearly take note that it is not feasable to directly implement any paper's filtering method for fulfilling our purpose. Here, I try to model using different filtering techniques, some combinations and newer developments to use the filter that leaves us with the most healthy signal so that it turns out to be the most useful for signal processing. A healthy signal in itself will solve problems that later might need work. We try to use filters that have minimal noise and cleanest interpretable signal. 

A. For Oscillatory type signals

1. Butterworth filter
2. Wavelet Denoising (db4)
3. FFT based filter

Further, I took a step forward by trying to see how an ensemble filter out of these 3 filters will work.
I'm calling this Ensemble Filter : SCAEF

Results: It performed at mid level with none of the individual features performing worse than the baseline. This rather proves that it learns the best of every filter and implies it onto the ultimate filter. The benefit is, a single filter would have some or the other feature that is performing worst. This ensemble technique covered up the weaknesses of each of these individual filters, furthermore contributing to a relatively healthier signal than that which would have been obtained by any single filter.

<div align="center">
  <sub>Research Project at IIT Gandhinagar · Private Repository</sub>
</div>
