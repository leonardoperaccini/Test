#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 18 15:30:29 2024

@author: leopera
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

file_path='/Users/leopera/Desktop/Fixed Income/Fixed Income Assignment/Non G4 Data set (BR-CH-NO-CZ).xlsx'
china_df = pd.read_excel(file_path, sheet_name= 'China', parse_dates = ['Dates'])
china_df.set_index('Dates', inplace=True)
china_df = china_df[:-1]
df=china_df[[ 'GCNY10YR Index.1', 'GCNY1YR Index' , 'CNCPIYOY Index' , 'RP1M Index' , 'SHSZ300 Index' , 'GT10 Govt']]
df=df.dropna()



### Factors and Signals
df['CN10Y_Change'] = df['GCNY10YR Index.1'].diff()

# Stock Market Momentum
df['6m_SMA']= df['SHSZ300 Index'].rolling(window=6).mean()
df['Stock_Mom']= np.where(df['SHSZ300 Index'] < df['6m_SMA'], 1, -1)

# US 10Y Change: month-over-month change in US 10Y yield
df['US10Y_Change'] = df['GT10 Govt'].diff()
df['USBond_Mom']= np.where(df['US10Y_Change'] < 0 , 1, -1)

# Repo Change: month-over-month change in 1M repo
df['Repo_Change'] = df['RP1M Index'].diff()
df['MoneyMarket_Mom']= np.where(df['Repo_Change'] < 0 , 1, -1)

# Carry
df['Slope'] = df['GCNY10YR Index.1'] - df['GCNY1YR Index']
rolling_window = 6
df['Slope_Volatility'] = df['Slope'].rolling(window=rolling_window).std()
df['Carry_to_Risk'] = df['Slope'] / df['Slope_Volatility']

threshold_high = df['Carry_to_Risk'].quantile(0.75)
threshold_low = df['Carry_to_Risk'].quantile(0.25)
df['Carry_to_Risk_Sig'] = np.where(
    df['Carry_to_Risk'] > threshold_high, 1,
    np.where(df['Carry_to_Risk'] < threshold_low, -1, 0))


df.dropna(inplace=True) 


## Regressions
#Stock Momentum
df_ols=df[['CN10Y_Change' ,'Stock_Mom']]
df_ols['CN10Y_Change']=df_ols['CN10Y_Change'].shift(-1)
df_ols=df_ols.dropna()
y= df_ols['CN10Y_Change']
X= df_ols['Stock_Mom']
X= sm.add_constant(X)
model = sm.OLS(y, X).fit()
print(model.summary())

#US Bond Momentum
df_ols_2=df[['CN10Y_Change' ,'USBond_Mom']]
df_ols_2['CN10Y_Change']=df_ols_2['CN10Y_Change'].shift(-1)
df_ols_2=df_ols_2.dropna()
y_2= df_ols_2['CN10Y_Change']
X_2= df_ols_2['USBond_Mom']
X_2= sm.add_constant(X_2)
model = sm.OLS(y_2, X_2).fit()
print(model.summary())

#Money Market Momentum
df_ols_3=df[['CN10Y_Change' ,'MoneyMarket_Mom']]
df_ols_3['CN10Y_Change']=df_ols_3['CN10Y_Change'].shift(-1)
df_ols_3=df_ols_3.dropna()
y_3= df_ols_3['CN10Y_Change']
X_3= df_ols_3['MoneyMarket_Mom']
X_3= sm.add_constant(X_3)
model = sm.OLS(y_3, X_3).fit()
print(model.summary())

#Carry Strategy
df_ols_4=df[['CN10Y_Change' ,'Carry_to_Risk_Sig']]
df_ols_4['CN10Y_Change']=df_ols_4['CN10Y_Change'].shift(-1)
df_ols_4=df_ols_4.dropna()
y_4= df_ols_4['CN10Y_Change']
X_4= df_ols_4['Carry_to_Risk_Sig']
X_4= sm.add_constant(X_4)
model = sm.OLS(y_4, X_4).fit()
print(model.summary())

#Combined Regression
df_ols_5=df[['CN10Y_Change' ,'Carry_to_Risk_Sig', 'Stock_Mom', 'USBond_Mom', 'MoneyMarket_Mom' ]]
df_ols_5['CN10Y_Change']=df_ols_5['CN10Y_Change'].shift(-1)
df_ols_5=df_ols_5.dropna()
y_5= df_ols_5['CN10Y_Change']
X_5= df_ols_5[['Carry_to_Risk_Sig', 'Stock_Mom', 'USBond_Mom', 'MoneyMarket_Mom']]
X_5= sm.add_constant(X_5)
model = sm.OLS(y_5, X_5).fit()
print(model.summary())


#Plots
plt.figure(figsize=(10, 6))
plt.plot(df['CN10Y_Change'], label='yield change')
plt.title('Change in 10-Year Yield Over Time')
plt.xlabel('Date')
plt.ylabel('Change in 10-Year Yield')
plt.grid(True)
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(df.index, df['Carry_to_Risk'], label='Carry-to-Risk Ratio')
plt.title('Carry-to-Risk Ratio Over Time')
plt.xlabel('Date')
plt.ylabel('Carry-to-Risk Ratio')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(df['6m_SMA'], label='6-Month Moving Average')
plt.title('6-Month Moving Average of Stock Index Over Time')
plt.xlabel('Date')
plt.ylabel('6-Month Moving Average of Stock Index')
plt.grid(True)
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(df['US10Y_Change'], label='US 10-Year Yield Change')
plt.title('Change in US 10-Year Government Bond Yield Over Time')
plt.xlabel('Date')
plt.ylabel('US 10-Year Yield Change')
plt.grid(True)
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(df['Repo_Change'], label='1-Month Repo Rate Change')
plt.title('Change in 1-Month Repo Rate Over Time')
plt.xlabel('Date')
plt.ylabel('1-Month Repo Rate Change')
plt.grid(True)
plt.legend()
plt.show()

correlation_matrix = df[['Stock_Mom', 'USBond_Mom', 'MoneyMarket_Mom', 'Carry_to_Risk_Sig']].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Signal Correlation')
plt.show()


### BackTesting
df['Combined_sig'] = (0.10 * -df['Carry_to_Risk_Sig']
                      + 0.3 * df['MoneyMarket_Mom']
                      + 0.3 * df['USBond_Mom']
                      + 0.3 * df['Stock_Mom'])

# Signals strategy
df['Position'] = np.where(df['Combined_sig'] > 0, 'Long', 'Short')
df['HPR'] = np.where(
    df['Position'] == 'Long',
    -10 * df['CN10Y_Change'],  # Long Position: Profit from price increase
    10 * df['CN10Y_Change']    # Short Position: Profit from price decrease
)
df['HPR']=df['HPR']/100
# Long on cash
df['Cash_Return'] = df['RP1M Index'].shift(1) / 100 / 12  # Convert annual rate to monthly
df['HPR_Cash'] = df['Cash_Return']

# Long only
df['HPR_Long_Only'] = -10 * df['CN10Y_Change']/100

# Cumulative Returns
df=df.dropna()
df['Cumulative_Return'] = (1 + df['HPR']).cumprod()
df['Cumulative_Return_Cash'] = (1 + df['HPR_Cash']).cumprod()
df['Cumulative_Return_Long_Only'] = (1 + df['HPR_Long_Only']).cumprod()

#Plots
plt.figure(figsize=(10, 6))
plt.plot(df.index, df['Cumulative_Return'], label='Signals Strategy')
plt.title('Cumulative Returns of Signals Strategy')
plt.xlabel('Date')
plt.ylabel('Cumulative Return')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(df.index, df['Cumulative_Return_Cash'], label='Long 1M Repo Strategy', color='green')
plt.title('Cumulative Returns: Long 1M Repo Strategy')
plt.xlabel('Date')
plt.ylabel('Cumulative Returns')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(df.index, df['Cumulative_Return_Long_Only'], label='Long 10Y Bond Strategy', color='blue')
plt.title('Cumulative Returns: Long 10Y Bond Strategy')
plt.xlabel('Date')
plt.ylabel('Cumulative Returns')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(df.index, df['Cumulative_Return'], label='Combined Strategy', color='orange')
plt.plot(df.index, df['Cumulative_Return_Cash'], label='Long 1M Repo Strategy', color='green')
plt.plot(df.index, df['Cumulative_Return_Long_Only'], label='Long 10Y Bond Strategy', color='blue')
plt.title('Cumulative Returns: Combined, 1M Repo, and 10Y Bond Strategies')
plt.xlabel('Date')
plt.ylabel('Cumulative Returns')
plt.legend()
plt.grid(True)
plt.show()



### Returns and Statistics
# Signals Strategy
total_return = df['Cumulative_Return'].iloc[-1] - 1
sharpe_ratio = df['HPR'].mean() / df['HPR'].std()
drawdown = (df['Cumulative_Return'] / df['Cumulative_Return'].cummax() - 1).min()
n_periods = df.shape[0]
years = n_periods / 12
initial_value = 1
final_value = df['Cumulative_Return'].iloc[-1]
annualized_return = ((final_value / initial_value) ** (1 / years) - 1) * 100

print(f"Total Return: {total_return:.2%}")
print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
print(f"Maximum Drawdown: {drawdown:.2%}")
print(f"Annualized Return: {annualized_return:.2f}%")

# Long Cash
total_return_Cash = df['Cumulative_Return_Cash'].iloc[-1] - 1
sharpe_ratio_Cash = df['HPR_Cash'].mean() / df['HPR_Cash'].std()
drawdown_Cash = (df['Cumulative_Return_Cash'] / df['Cumulative_Return_Cash'].cummax() - 1).min()
n_periods = df.shape[0]
years = n_periods / 12
initial_value = 1
final_value_Cash = df['Cumulative_Return_Cash'].iloc[-1]
annualized_return_Cash = ((final_value_Cash / initial_value) ** (1 / years) - 1) * 100

print(f"Total Return Cash: {total_return_Cash:.2%}")
print(f"Sharpe Ratio Cash: {sharpe_ratio_Cash:.2f}")
print(f"Maximum Drawdown Cash: {drawdown_Cash:.2%}")
print(f"Annualized Return Cash: {annualized_return_Cash:.2f}%")

# Long only
total_return_Long_Only = df['Cumulative_Return_Long_Only'].iloc[-1] - 1
sharpe_ratio_Long_Only = df['HPR_Long_Only'].mean() / df['HPR_Long_Only'].std()
drawdown_Long_Only = (df['Cumulative_Return_Long_Only'] / df['Cumulative_Return_Long_Only'].cummax() - 1).min()
n_periods = df.shape[0]
years = n_periods / 12
initial_value = 1
final_value_Long_Only = df['Cumulative_Return_Long_Only'].iloc[-1]
annualized_return_Long_Only = ((final_value_Long_Only / initial_value) ** (1 / years) - 1) * 100

print(f"Total Return Long Only: {total_return_Long_Only:.2%}")
print(f"Sharpe Ratio Long Only: {sharpe_ratio_Long_Only:.2f}")
print(f"Maximum Drawdown Long Only: {drawdown_Long_Only:.2%}")
print(f"Annualized Return Long Only: {annualized_return_Long_Only:.2f}%")

