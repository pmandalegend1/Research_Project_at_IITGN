# Research_Project_at_IITGN
Time Series Modelling of Sensor data

TIME SERIES DATA ANALYSIS

Time series data are generally characterized by their temporal nature. This temporal nature adds a trend or seasonality to the data that makes it compatible for time series analysis and forecasting.

Future trends, detecting patterns, anomalies, risk mitigation, strategic planning and it acts as a competitive advantage. 

Time series data follows a trend, has seasonality, cyclicality and could be irregular (random noise) as well.

Used when historical data is consistent and trends exist in data.

It could be univariate or multivariate / continuous or discrete time series / stationary or non (based on mean, variance and pattern


Preprocessing

1. Handle the missing values (fill or interpolate)
2. Dealing with Outliers (check boxplots)
3. Stationarity and Transformation by differencing, detrending or deseasonalizing (stabilize mean & variance)
4. Normalization of data to bring it all to one scale
5. Transformations to reduce variability and improve predicatability

Methods in preprocessing

A. Stationarity:
1. Plot the data
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("",header=0, index_col=0)
plt.plot(data) #line plot for the distributino of the data

plt.xlabel('X-axis label') #replace with appropriate label
plt.ylabel('Y-axis label') #replace with appropriate label
plt.title('Title of the Plot') #replace with appropriate title
plt.show()


2. Split the data into groups and calculate mean and variance for each one:-
parts = int(len(values)/3)
part_1, part_2, part_3 = values[0:parts], values[parts:(
    parts*2)], values[(parts*2):(parts*3)]
mean_1, mean_2, mean_3 = part_1.mean(), part_2.mean(), part_3.mean()
var_1, var_2, var_3 = part_1.var(), part_2.var(), part_3.var()
print('mean1=%f, mean2=%f, mean2=%f' % (mean_1, mean_2, mean_3))
print('variance1=%f, variance2=%f, variance2=%f' % (var_1, var_2, var_3))

Sometimes this method can fail for some distributions, like log-norm distributions.
values = log(data.values)
plt.plot(values)

3. Augmented Dickey Fuller test - whether univariate time series data is stationary or not. Determines how strongly, a univariate time series data follows a trend. 
Define H0 - null hypothesis (non stationary)
define h1 - alternate hypothesis ( stationary)

if p > 0.05 fails to reject the null hypothesis, else if p <= 0.05 reject the null hypothesis

#adfuller - check whether the data is stationary or not.
Apply on the log data as well.
from statsmodels.tsa.stattools import adfuller
res = adfuller(values)
print('Augmneted Dickey_fuller Statistic: %f' % res[0])
print('p-value: %f' % res[1])
print('critical values at different levels:')
for k, v in res[4].items():
    print('\t%s: %.3f' % (k, v))


B. Seasonal Adjustment and differential time series- To isolate and understand the non-seasonal components of a time series, such as trends and irregular fluctuations.
1.  Identifying seasonal patterns
2. Decomposition into trend, seasonal and residual components.
3. Adjustment.

Seasonality can be broken doen into a trend, a seasonal and an irregular (error  / whitenoise - no correlation of the data points with each other) component.

Additive Decomposition
Yt = Tt + St + Et
Yt is actual value of time series
Yt = Tt + St * It

Trend Estimation: Simple Moving Average(SMA) or Exponential smoothening
SMA =( Yt-k+1 + ... + Yt )/ k where k is the number of periods
Detrended Series = yt - Moving Average

Seasonal Component Estimation = 1/n (summation of) detrained series
(n is the number of seasons)

Calculate residuals: 
Residuals = Detrended Series - Seasonal Component


Seasonal Differencing -calculating differences between successive observations  resulting in a new series of data points. it is to remove non constant variation and trends from a series while also stabilizing the mean. Important or else we can assume stationarity in data.

Types
First order diff.- Removes immediate trend from the data (rate of change between consecutive observations)
Yt' = Yt - Yt-1

Second order diff. - Removes the trend in the rate of change (but could remove some info of the original data and can increase variance)


import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
url = ''
df = pd.read_csv(url)
df['Month'] = pd.to_datetime(df['Month'])
df.set_index('Month', inplace=True)

# Seasonal adjustment
result = sm.tsa.seasonal_decompose(df['Passengers'], model='multiplicative', period=12)
df['Seasonal_Adjusted'] = result.resid

# Differencing
df['Differenced'] = df['Passengers'].diff()


Moving average model
type of time series analysis model (used in econometrics for trends)
Present value of the time series depends on the linear combination of the past white noise error terms of the time series. 
Xt = c + max + etc

Higher the value of the order of moving average model q, the model will no longer memory

Difference from RA model which looks like: is : Xt = c + M1Xtai + M2

