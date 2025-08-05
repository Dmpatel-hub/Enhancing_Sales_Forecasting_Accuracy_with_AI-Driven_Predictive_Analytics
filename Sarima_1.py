# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import zscore  # Import for outlier removal

# Load dataset and ensure date parsing
df = pd.read_csv('Retail_updateddata.csv', parse_dates=['Date'])
df = df.sort_values(by='Date')  # Maintain chronological order

# Convert 'Price' column to numeric to avoid errors
df['Price'] = pd.to_numeric(df['Price'], errors='coerce')

# Exploratory Data Analysis (EDA)
print(df.describe())
print(df.info())

# Plot correlation heatmap (Fixing string issues in numerical columns)
df_numeric = df.select_dtypes(include=[np.number])  # Select only numerical columns
plt.figure(figsize=(10, 8))
sns.heatmap(df_numeric.corr(), annot=True, cmap='coolwarm')
plt.show()

# Filter for a specific Product and Category
product_id = 'P0016'
category_filter = 'Groceries'
filtered_df = df[(df['Product ID'] == product_id) & (df['Category'] == category_filter)].copy()

# Check for missing values before feature engineering
print(f"Dataset Size Before Filtering: {df.shape}")
print(f"Filtered Dataset Size (Category: {category_filter}, Product: {product_id}): {filtered_df.shape}")
print("Missing Values in Filtered Data:")
print(filtered_df.isnull().sum())

# Drop NaN values in 'Price' before further processing
filtered_df.dropna(subset=['Price'], inplace=True)

# --- 1. Feature Engineering: Add Lag Features ---
for i in range(1, 13):  # Extend lag features to 12
    filtered_df[f'Lag_{i}'] = filtered_df['Price'].shift(i)

# --- 2. Moving Averages & Trend Features ---
filtered_df['Rolling_Mean_14'] = filtered_df['Price'].rolling(window=14).mean()
filtered_df['Rolling_Std_14'] = filtered_df['Price'].rolling(window=14).std()
filtered_df['Rolling_Mean_30'] = filtered_df['Price'].rolling(window=30).mean()
filtered_df['Rolling_Std_30'] = filtered_df['Price'].rolling(window=30).std()

# --- 3. Categorical Time-Based Features ---
filtered_df['Day_of_Week'] = filtered_df['Date'].dt.dayofweek
filtered_df['Month'] = filtered_df['Date'].dt.month
filtered_df['Quarter'] = filtered_df['Date'].dt.quarter

# --- 4. External Factors (If Available) ---
if 'Holiday/Promotion' in df.columns:
    filtered_df['Holiday_Promotion'] = df['Holiday/Promotion']
if 'Competitor Pricing' in df.columns:
    filtered_df['Competitor_Pricing'] = df['Competitor Pricing']

# --- 5. Remove Outliers Using Z-Score ---
filtered_df['Price_Zscore'] = zscore(filtered_df['Price'])
filtered_df = filtered_df[(filtered_df['Price_Zscore'].abs() < 3)]
filtered_df.drop(columns=['Price_Zscore'], inplace=True)  # Drop temp column

# Drop NaN values after feature engineering
filtered_df.dropna(inplace=True)

# --- 6. Define Features and Target Variable ---
features = [
    'Lag_1', 'Lag_2', 'Lag_3', 'Lag_4', 'Lag_5', 'Lag_6', 'Lag_7', 'Lag_8', 'Lag_9', 'Lag_10', 'Lag_11', 'Lag_12',
    'Rolling_Mean_14', 'Rolling_Std_14', 'Rolling_Mean_30', 'Rolling_Std_30',
    'Day_of_Week', 'Month', 'Quarter'
]
target = 'Price'

# --- 7. Splitting into Training & Testing Data (80-20 Split) ---
split = int(len(filtered_df) * 0.8)
train, test = filtered_df.iloc[:split], filtered_df.iloc[split:]

# --- 8. Train SARIMA Model ---
sarima_model = SARIMAX(train[target],
                       order=(2, 1, 2),  # ARIMA(p,d,q) = (2,1,2)
                       seasonal_order=(1, 1, 1, 7),  # Seasonal ARIMA (P,D,Q,s)
                       enforce_stationarity=False,
                       enforce_invertibility=False)

sarima_results = sarima_model.fit()
print(sarima_results.summary())

# --- 9. Forecasting on Test Data ---
forecast_steps = len(test)
sarima_forecast = sarima_results.get_forecast(steps=forecast_steps)
predicted_price = sarima_forecast.predicted_mean.values

# Ensure alignment of arrays before creating results DataFrame
min_len = min(len(test), len(predicted_price))

# --- 10. Evaluation Metrics ---
actual_price = test[target].values[:min_len]
mae = mean_absolute_error(actual_price, predicted_price[:min_len])
rmse = np.sqrt(mean_squared_error(actual_price, predicted_price[:min_len]))

# Akaike Information Criterion (AIC) & Bayesian Information Criterion (BIC)
aic = sarima_results.aic
bic = sarima_results.bic

# Mean Absolute Percentage Error (MAPE) Calculation
mape = np.mean(np.abs((actual_price - predicted_price[:min_len]) / actual_price)) * 100 if not any(actual_price == 0) else np.nan

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"AIC: {aic:.2f}")
print(f"BIC: {bic:.2f}")
print(f"MAPE: {mape:.2f}%")

# --- 11. Store Predictions into a DataFrame ---
results_df = pd.DataFrame({
    'Date': test['Date'].values[:min_len],
    'Category': test['Category'].values[:min_len],
    'Actual Price': actual_price,
    'Predicted Price': predicted_price[:min_len],
    'Actual Units Sold': test['Units Sold'].values[:min_len]  # Include this if Units Sold is part of the dataset
})

# Save results
results_df.to_csv('Predicted_Results_Sarima_1.csv', index=False)
print("Results saved to 'Predicted_Results_Sarima_1.csv'.")

# --- 12. Visualization: Actual vs. Predicted Prices ---
plt.figure(figsize=(10, 6))
plt.plot(results_df['Date'], results_df['Actual Price'], label='Actual Price', color='blue', marker='o', linestyle='-')
plt.plot(results_df['Date'], results_df['Predicted Price'], label='Predicted Price', color='red', marker='x', linestyle='--')

plt.suptitle(f' Sarima Model-1 \nComparison of Actual vs Predicted')

plt.title('Using Method|  SARIMA (2,1,2)(1,1,1,7) | AIC: 5519.55 | BIC: 5550.12 | MAE: 23.01 | RMSE: 26.35 | MAPE: 59.15%')
#plt.title(f'Actual vs Predicted Prices for {category_filter} - {product_id}')
plt.xlabel('Date')
plt.ylabel('Units Sold')
plt.legend()
plt.grid(True)
plt.show()
