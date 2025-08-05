# Import necessary libraries for data handling and visualization
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import boxcox
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_absolute_error, mean_squared_error
import statsmodels.api as sm

# Load the dataset and parse dates for proper time-series analysis
df = pd.read_csv('Retail_updateddata.csv', parse_dates=['Date'])
df = df.sort_values(by='Date')  # Ensure the data is ordered by date

# Initial Exploratory Data Analysis (EDA) to understand the dataset
print(df.describe())  # Provides summary statistics for numerical columns
print(df.info())  # Provides information about the dataset including the data types and number of non-null values

# Visualize the distribution of all numerical features
df.hist(figsize=(10, 8))
plt.show()  # Display histograms for each numerical feature

# Explore the relationship between price and units sold with a scatter plot
plt.scatter(df['Price'], df['Units Sold'])
plt.xlabel('Price')
plt.ylabel('Units Sold')
plt.title('Price vs. Units Sold Scatter Plot')
plt.show()  # Display scatter plot

# Analyze correlations among numerical features with a heatmap
numeric_cols = df.select_dtypes(include=[np.number])  # Select only numeric columns
plt.figure(figsize=(10, 8))
sns.heatmap(numeric_cols.corr(), annot=True, cmap='coolwarm')
plt.show()  # Display heatmap

# Filter the data for a specific product and category
product_id = 'P0016'
category_filter = 'Groceries'
filtered_df = df[(df['Product ID'] == product_id) & (df['Category'] == category_filter)].copy()

# Check for minimum value in the 'Units Sold'
min_units_sold = filtered_df['Units Sold'].min()

# Calculate offset if minimum value is less than or equal to 0
offset = 0
if min_units_sold <= 0:
    offset = abs(min_units_sold) + 1  # Adding 1 to ensure all data is positive

# Apply offset and perform Box-Cox transformation
filtered_df['Units Sold'] = filtered_df['Units Sold'] + offset
filtered_df['Units Sold'], lam = boxcox(filtered_df['Units Sold'])
print(f"Lambda for Box-Cox Transformation: {lam}")

# Seasonal Decomposition to check for seasonality
decomposition = seasonal_decompose(filtered_df['Units Sold'], model='additive', period=12)  # Adjust period based on data
fig = decomposition.plot()
plt.show()

# Prepare data for modeling
target = 'Units Sold'

# Retain original price data for output
filtered_df['Actual Price'] = df.loc[filtered_df.index, 'Price']

# Split the data into training and testing sets
split = int(len(filtered_df) * 0.8)
train_data = filtered_df.iloc[:split]
test_data = filtered_df.iloc[split:]

# Prepare data for the ARIMA model
Y_train = train_data[target]
Y_test = test_data[target]

# Grid search for p, d, q values
best_aic = float("inf")
best_order = None
best_mdl = None

for p in range(4):  # Extended range for p
    for d in range(3):  # Extended range for d
        for q in range(4):  # Extended range for q
            try:
                model = ARIMA(Y_train, order=(p, d, q))
                results = model.fit()
                if results.aic < best_aic:
                    best_aic = results.aic
                    best_order = (p, d, q)
                    best_mdl = results
            except:
                continue

print(f'Best AIC: {best_aic} at ARIMA order {best_order}')

# Fit the best model
best_model_fit = ARIMA(Y_train, order=best_order).fit()

# Print model summary and diagnostics
print(best_model_fit.summary())
best_model_fit.plot_diagnostics(figsize=(15, 12))
plt.show()

# Forecast using the ARIMA model
predicted_units_sold = best_model_fit.forecast(steps=len(Y_test))

# Evaluate the model and print results
mae = mean_absolute_error(Y_test, predicted_units_sold)
rmse = np.sqrt(mean_squared_error(Y_test, predicted_units_sold))
print(f"MAE: {mae:.2f}, RMSE: {rmse:.2f}, AIC: {best_model_fit.aic:.2f}, BIC: {best_model_fit.bic:.2f}")

# Compile final results for analysis
results_df = pd.DataFrame({
    'Date': test_data['Date'].values,
    'Category': test_data['Category'].values,
    'Actual Price': test_data['Actual Price'].values,
    'Actual Units Sold': Y_test.values,
    'Predicted Units Sold': predicted_units_sold.values
})
results_df.to_csv('Predicted_Results_ARIMA.csv', index=False)
print("Results saved to 'Predicted_Results_ARIMA.csv'.")

# Visualize the results
plt.figure(figsize=(10, 6))
plt.plot(results_df['Date'], results_df['Actual Units Sold'], label='Actual Units Sold', color='blue', marker='o', linestyle='-')
plt.plot(results_df['Date'], results_df['Predicted Units Sold'], label='Predicted Units Sold', color='red', marker='x', linestyle='--')

plt.suptitle('Arima Model \n Comparison of Actual vs Predicted')
plt.title('Using Method|  ARIMA (Grid Search Optimized) | MAE: 4.53 | RMSE: 5.36 | AIC: 3958.8')

plt.xlabel('Date')
plt.ylabel('Units Sold')
plt.legend()
plt.grid(True)
plt.show()
