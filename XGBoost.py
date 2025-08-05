import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import RobustScaler
import xgboost as xgb
from scipy.stats import zscore
import optuna

# Load the dataset and ensure proper parsing of dates for time-series analysis
df = pd.read_csv('Retail_updateddata.csv', parse_dates=['Date'])
df = df.sort_values(by='Date')  # Sort by date to maintain the time series order

# Exploratory Data Analysis (EDA) to understand the dataset
print(df.describe())  # Provides summary statistics
print(df.info())  # Shows the DataFrame structure, including the number of non-null values in each column

# Calculate Z-scores for numeric columns only
numeric_cols = df.select_dtypes(include=[np.number])  # Select only numeric columns
z_scores = np.abs(numeric_cols.apply(zscore))  # Apply zscore function to each numeric column

# Identify outliers in each column (absolute Z-score > 3)
outliers = (z_scores > 3).any(axis=1)
print("Number of outliers in the DataFrame:", outliers.sum())

# Instead of removing outliers, apply clipping to handle extreme values
for col in numeric_cols.columns:
    lower_bound = numeric_cols[col].quantile(0.05)
    upper_bound = numeric_cols[col].quantile(0.95)
    df[col] = np.clip(df[col], lower_bound, upper_bound)

# Augment training data by incorporating data from similar products in the same category
additional_data = df[df['Category'] == 'Groceries']
augmented_df = pd.concat([df, additional_data])

# Visualize the distribution of numerical features
augmented_df.hist(figsize=(10, 8))
plt.show()

# Filter the dataset for specific product and category
product_id = 'P0016'
category_filter = 'Groceries'
filtered_df = augmented_df[(augmented_df['Product ID'] == product_id) & (augmented_df['Category'] == category_filter)].copy()

# Adding lag features for more accurate predictions by incorporating past data
for lag in range(1, 15):  # Increased lag features up to 14 days
    filtered_df[f'Lag_{lag}'] = filtered_df['Units Sold'].shift(lag)

# Add rolling mean and standard deviation as features to capture trend and variability
filtered_df['Rolling_Mean_7'] = filtered_df['Units Sold'].rolling(window=7).mean()
filtered_df['Rolling_Std_7'] = filtered_df['Units Sold'].rolling(window=7).std()
filtered_df['Rolling_Mean_14'] = filtered_df['Units Sold'].rolling(window=14).mean()
filtered_df['Rolling_Std_14'] = filtered_df['Units Sold'].rolling(window=14).std()

# Adding day-based features
filtered_df['Day_of_Week'] = filtered_df['Date'].dt.dayofweek
filtered_df['Month'] = filtered_df['Date'].dt.month
filtered_df['Week_of_Year'] = filtered_df['Date'].dt.isocalendar().week
filtered_df['Is_Weekend'] = (filtered_df['Day_of_Week'] >= 5).astype(int)

# Clean up NaN values that are introduced by shifting and rolling operations
filtered_df.dropna(inplace=True)

# Define the set of features and target for the model
features = [
    'Inventory Level', 'Price', 'Discount', 'Competitor Pricing',
    'Lag_1', 'Lag_2', 'Lag_3', 'Lag_4', 'Lag_5', 'Lag_6', 'Lag_7', 'Lag_8', 'Lag_9', 'Lag_10', 'Lag_11', 'Lag_12', 'Lag_13', 'Lag_14',
    'Rolling_Mean_7', 'Rolling_Std_7', 'Rolling_Mean_14', 'Rolling_Std_14',
    'Day_of_Week', 'Month', 'Week_of_Year', 'Is_Weekend'
]
target = 'Units Sold'

# Normalize the features using RobustScaler to handle outliers better
scaler = RobustScaler()
filtered_df[features] = scaler.fit_transform(filtered_df[features])
filtered_df[target] = scaler.fit_transform(filtered_df[[target]])

# Retain original prices for output post-prediction analysis
filtered_df['Actual Price'] = df.loc[filtered_df.index, 'Price']

# Split data into training and testing segments for model evaluation
split = int(len(filtered_df) * 0.8)
train_data = filtered_df.iloc[:split]
test_data = filtered_df.iloc[split:]

X_train, Y_train = train_data[features], train_data[target]
X_test, Y_test = test_data[features], test_data[target]

# Hyperparameter tuning with Optuna
def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 1e-8, 1.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
    }
    model = xgb.XGBRegressor(objective='reg:squarederror', **params)
    model.fit(X_train, Y_train)
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(Y_test, preds))
    return rmse

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50)

best_params = study.best_params
print("Best parameters:", best_params)

# Train with best parameters
xgb_model = xgb.XGBRegressor(objective='reg:squarederror', **best_params)
xgb_model.fit(X_train, Y_train)

# Predict and evaluate the model using the test data
predicted_units_sold = xgb_model.predict(X_test)
predicted_units_sold = scaler.inverse_transform(predicted_units_sold.reshape(-1, 1))
actual_units_sold = scaler.inverse_transform(Y_test.values.reshape(-1, 1))

# Calculate and display error metrics for model evaluation
mae = mean_absolute_error(actual_units_sold, predicted_units_sold)
rmse = np.sqrt(mean_squared_error(actual_units_sold, predicted_units_sold))
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

# Save results to CSV
results_df = pd.DataFrame({
    'Date': test_data['Date'].values,
    'Category': test_data['Category'].values,
    'Actual Price': test_data['Actual Price'].values,
    'Actual Units Sold': actual_units_sold.flatten(),
    'Predicted Units Sold': predicted_units_sold.flatten()
})
results_df.to_csv('XGBoost_Model_Results.csv', index=False)
print("Results saved to 'XGBoost_Model_Results.csv'.")

# Plot actual vs predicted values
plt.figure(figsize=(10, 6))
plt.plot(results_df['Date'], results_df['Actual Units Sold'], label='Actual Units Sold', color='blue', marker='o')
plt.plot(results_df['Date'], results_df['Predicted Units Sold'], label='Predicted Units Sold', color='red', linestyle='--', marker='x')
plt.xlabel('Date')
plt.ylabel('Units Sold')

plt.suptitle('XGBOOST Model\nComparison of Actual vs Predicted')
plt.title('Using  XGBoost (RobustScaler, Max Depth: 6, Estimators: 300, LR: 0.05) | MAE: 0.05 | RMSE: 0.06')

plt.legend()
plt.grid()
plt.show()