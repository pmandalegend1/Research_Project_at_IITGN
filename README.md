# Piezoresistive Sensor Data Analysis using AI / ML

## Introduction

Vibration analysis is the process of evaluating the vibration characteristics of a machine or structure.  
Vibration signals convey more information than others for predictive maintenance, a maintenance technique based on the condition of machines. Other techniques are oil (lubricant) analysis, infrared thermography, and sound pattern analysis. Vibration analysis is a key predictive maintenance technique (among others), since it can identify the problem of machines before they become too serious and cause unscheduled downtime . Ref- Lab-Scale Vibration Analysis Dataset and Baseline Methods for Machinery Fault Diagnosis with Machine Learning

## Most relevant paper acc to current work

{Springer} Lab-Scale Vibration Analysis Dataset and Baseline Methods for Machinery Fault Diagnosis with Machine Learning
Link: https://link.springer.com/article/10.1007/s42417-023-00959-9

## Overall Process Flow

- INCOMING RAW DATA
- SIMPLE EDA
- DATA CLEANING AND STUDIES (multiple) (imp)
- EDA FOR ML (imp)
- FEATURE EXTRACTION 
- MODEL TRAINING
- MODEL OUTPUT AND FIXING

## STEP 1 [GENERAL APPROACH]

### EDA : Exploratory Data Analysis

Initial preview of the data we are to work with. Gives a clear peek into what we are to operate with for obtaining results Also provides insights as to how to go about cleaning the data for the intended purpose, i.e Virational Analysis.

### Steps I implemented here in EDA are:

1. File imported and read based on the extension  
2. File overview is shown  
3. Description of columns  
4. Check missing values and option for imputation  
5. Option to swap, rename, reorder, sort columns in the file.  
6. Check unique values in a column  
7. View the correlation matrix  
8. Plot data in any basic plot format  
9. Outlier detection using boxplots  

## STEP 2 [GENERAL APPROACH]

### Data Cleaning (Signal processing)

After looking at insights, we now look at how our data is to be cleaned up followed by trying to view the cleaned up signal (cleaned up after removing noise from the signals we had initially obtained in time and resistance format)

### Process flow we are implementing after EDA

#### 1. Normalization of Resistance

Since different machinery have different Ro, we need to normalize these values.

```
Delta R/ Ro = Guage factor * E(t)....... where Strain E(t) = Asin(2*3.14*f*t + PHI)
```

#### 2. Detrend (removing shift in data)

Since we aim to apply bandpass filter, it assumes incoming data is stationary and there is no drift. So in order to remove any drift, we detrend it by subracting drift calculated from the realtive resistance.

#### 3. Bandpass filtering

Restricts signal bandwidth strictly to the frequency domain of the cyclical event, eliminating out-of-band noise, thus acting as a polishing for the signals,

#### 4. Sav-Gol filter

The Savitzky-Golay (SavGol) filter assumes the underlying signal is continuous and can be accurately approximated by a low order polynomial within a moving time window. It also requires data points to be uniformly spaced.

1. low frequency baseline preservation  
2. high frequency noise subtraction  

Assumptions of Sav-Gol are Stationarity, Continous and Oscillatory.  
Also assumes that the noise is additive, zero-mean, and high-frequency.

## STEP 3. [CASE HANDLING (based on signal trend /physics)]

### Signal Characterization

Upon handling trial data that was a mix of manual vibrations, centrifuge and mobile haptic sensor vibrations.  
Data from these means were not consistent in terms of signal type and linearity, and had to be classified into its respective type

### Possible types of incoming signals and suggested methods for filtering

#### 1. General approach mentioned above.

proof : Digital Butterworth Bandpass Filter

#### 2. Binary / Switching data signals

Median filtering, Event extraction [no bandpass or detrending]

#### 3. Step Signals (linear or non linear)

SavGol filtering is the most apt one.

Here global detrending is mathematically invalid, also bandpass filters fail since bandpass needs a low and high pass filter acting as cutoffs which can't be applied for a non AC like signal

This is proved by Linear Detrending Distortion Proof and Bandpass / High-Pass Filter Decay Proof

## Other approaches in research papers:

- Lab-Scale Vibration Analysis Dataset and Baseline Methods for Machinery Fault Diagnosis with Machine Learning {Springer} - FFT followed by FILTERING followed by Normalization  

- Nature - UAV paper's preprocessing pipeline explicitly only uses Bandpass filtering followed by windowing in the stipulated time frame
