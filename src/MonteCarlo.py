import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch
import torch.nn as nn
import torch.optim as optim

df = pd.read_pickle("data/input/options_data_filtered.pkl")

# Strip leading and trailing spaces from column names
df.columns = df.columns.str.strip()

# Remove brackets and commas from column names
df.columns = df.columns.str.replace(r'[\[\],]', '', regex=True).str.strip()

# Print cleaned column names
#print(df.columns.tolist())


# Convert columns to appropriate types
df['QUOTE_DATE'] = pd.to_datetime(df['QUOTE_DATE'])
df['EXPIRE_DATE'] = pd.to_datetime(df['EXPIRE_DATE'])
df['QUOTE_READTIME'] = pd.to_datetime(df['QUOTE_READTIME'])

# Convert object columns to numeric, coercing errors
for col in ['C_IV', 'P_IV', 'C_VOLUME', 'P_VOLUME']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Filter invalid data
df = df[(df['C_VOLUME'] > 0) & (df['P_VOLUME'] > 0)]
df = df[(df['C_IV'] > 0) & (df['P_IV'] > 0)]

# Calculate mid prices
df['C_MID'] = (df['C_BID'] + df['C_ASK']) / 2
df['P_MID'] = (df['P_BID'] + df['P_ASK']) / 2

# Calculate moneyness
df['Moneyness'] = df['UNDERLYING_LAST'] / df['STRIKE']

# Check processed data
#print(df.head())
#print(df.info())
print(df.describe())

# Log-transform C_IV, P_IV, and C_VOLUME
df['log_C_IV'] = np.log1p(df['C_IV'])  # Use log1p to handle zeros
df['log_P_IV'] = np.log1p(df['P_IV'])
df['log_C_VOLUME'] = np.log1p(df['C_VOLUME'])

#Error Checks
#print(df.dtypes)
# print("Unique values in C_SIZE:")
# print(df['C_SIZE'].unique())

# print("\nUnique values in P_SIZE:")
# print(df['P_SIZE'].unique())

# Split 'C_SIZE' into two columns
df[['C_SIZE_1', 'C_SIZE_2']] = df['C_SIZE'].str.strip().str.split('x', expand=True).astype(float)
# Split 'P_SIZE' into two columns
df[['P_SIZE_1', 'P_SIZE_2']] = df['P_SIZE'].str.strip().str.split('x', expand=True).astype(float)

df.drop(columns=['C_SIZE', 'P_SIZE'], inplace=True)

#Correlation Matrix
correlation_matrix = df.corr()

#Choice of Option
Option = "Call"
#Option = "Put"

#Target Variable
if Option == "Call":
    target_variable = 'C_IV'
else:
    target_variable = "P_IV"

# Print correlations with the target variable
correlations_with_target = correlation_matrix[target_variable].sort_values(ascending=False)
print("Correlations with the target variable:")
print(correlations_with_target)

#Selected Features
if Option == "Call":
    selected_features = ['Moneyness', 'STRIKE_DISTANCE', 'C_LAST', 'C_BID', 'C_ASK', 'C_MID', 'C_DELTA', 'C_VEGA', 'UNDERLYING_LAST', 'C_RHO', 'C_SIZE_1', 'C_SIZE_2', 'DTE', 'C_VOLUME', 'C_GAMMA', 'C_THETA', 'STRIKE']
else:
    selected_features = ['Moneyness', 'STRIKE_DISTANCE', 'P_LAST', 'P_BID', 'P_ASK', 'P_MID', 'P_DELTA', 'P_VEGA', 'UNDERLYING_LAST', 'P_RHO', 'P_SIZE_1', 'P_SIZE_2', 'DTE', 'P_VOLUME', 'P_GAMMA', 'P_THETA', 'STRIKE']

#Training-Testing Split
# Split features and target
X = df[selected_features]
y = df[target_variable]  # Replace with your target variable

# Create training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Hyperparameter Grid Search
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

#best parameters after the first run
param_grid = {
    'n_estimators': [200],
    'max_depth': [None],
    'min_samples_split': [2],
    'min_samples_leaf': [1]
}

grid_search = GridSearchCV(estimator=RandomForestRegressor(random_state=42),
                           param_grid=param_grid,
                           cv=3,  # 3-fold cross-validation
                           scoring='neg_mean_squared_error',
                           verbose=2,
                           n_jobs=-1)

grid_search.fit(X_train, y_train)

# Best model
best_rf = grid_search.best_estimator_
print(f"Best Parameters: {grid_search.best_params_}")

# Evaluate the best model
y_train_pred = best_rf.predict(X_train)
y_test_pred = best_rf.predict(X_test)

train_mse = mean_squared_error(y_train, y_train_pred)
train_mae = mean_absolute_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

print(f"Training Data - MSE: {train_mse}, MAE: {train_mae}")
print(f"Test Data - MSE: {test_mse}, MAE: {test_mae}")

# Monte Carlo Simulation with Tracking MSE and MAE
def monte_carlo_simulation_with_error_tracking(model, X_test, y_test, num_simulations=100):
    simulated_results = []
    simulation_mse = []
    simulation_mae = []
    cumulative_predictions = np.zeros(X_test.shape[0])
    
    for i in range(num_simulations):
        # Add random noise to the features
        noise = np.random.normal(0, 0.01, X_test.shape)
        simulated_X = X_test + noise
        
        # Predict using the model
        simulated_y = model.predict(simulated_X)
        cumulative_predictions += simulated_y  # Aggregate predictions
        simulated_results.append(simulated_y)
        
        # Calculate mean predictions so far
        mean_predictions = cumulative_predictions / (i + 1)
        
        # Calculate MSE and MAE for mean predictions
        mse_sim = mean_squared_error(y_test, mean_predictions)
        mae_sim = mean_absolute_error(y_test, mean_predictions)
        simulation_mse.append(mse_sim)
        simulation_mae.append(mae_sim)
    
    return pd.DataFrame(simulated_results), simulation_mse, simulation_mae, cumulative_predictions / num_simulations

# Run the Monte Carlo simulation with tracking
simulated_results, simulation_mse, simulation_mae, final_mean_predictions = monte_carlo_simulation_with_error_tracking(best_rf, X_test.values, y_test)

# Analyze the simulation results
std_predictions = simulated_results.std(axis=0)

# Print prediction standard deviation
print(f"Prediction Standard Deviation (Average): {std_predictions.mean()}")

# Create a 2x2 grid for plots
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Plot Final Mean Predictions (Histogram)
axes[0, 0].hist(final_mean_predictions, bins=50, alpha=0.6, color='orange')
axes[0, 0].set_title("Final Mean Predictions")
axes[0, 0].set_xlabel("Predicted Value")
axes[0, 0].set_ylabel("Frequency")

# Plot Prediction Standard Deviation (Histogram)
axes[0, 1].hist(std_predictions, bins=50, alpha=0.6, color='purple')
axes[0, 1].set_title("Prediction Standard Deviation")
axes[0, 1].set_xlabel("Standard Deviation")
axes[0, 1].set_ylabel("Frequency")

# Plot MSE for Simulations
axes[1, 0].plot(simulation_mse, color='red', linewidth=1)
axes[1, 0].set_title("Mean Squared Error (MSE)")
axes[1, 0].set_xlabel("Simulation")
axes[1, 0].set_ylabel("MSE")

# Plot MAE for Simulations
axes[1, 1].plot(simulation_mae, color='blue', linewidth=1)
axes[1, 1].set_title("Mean Absolute Error (MAE)")
axes[1, 1].set_xlabel("Simulation")
axes[1, 1].set_ylabel("MAE")

# Adjust layout
plt.tight_layout()
plt.show()


# # Option price prediction (example)
# def simulate_option_price(underlying_price, strike_price, risk_free_rate, time_to_maturity, volatility, simulations=10000):
#     dt = time_to_maturity / simulations
#     prices = [underlying_price]
#     for _ in range(simulations):
#         shock = np.random.normal(0, np.sqrt(dt) * volatility)
#         new_price = prices[-1] * np.exp((risk_free_rate - 0.5 * volatility**2) * dt + shock)
#         prices.append(new_price)
#     return np.mean(prices)

# # Example parameters
# underlying_price = df['UNDERLYING_LAST'].mean()
# strike_price = df['STRIKE'].mean()
# risk_free_rate = 0.01  # 1%
# time_to_maturity = 30 / 365  # 30 days
# volatility = np.mean(mean_predictions)  # Average predicted volatility

# simulated_option_price = simulate_option_price(underlying_price, strike_price, risk_free_rate, time_to_maturity, volatility)
# print(f"Simulated Option Price: {simulated_option_price}")

# Plot 1: Actual vs Predicted Values
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_test_pred, alpha=0.6, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--', linewidth=2)
plt.title("Actual vs Predicted Implied Volatility")
plt.xlabel("Actual Implied Volatility")
plt.ylabel("Predicted Implied Volatility")
plt.grid(True)
plt.show()

# Plot 2: Actual and Predicted Implied Volatility vs. DTE
plt.figure(figsize=(12, 6))
plt.scatter(df.loc[X_test.index, 'DTE'], y_test, color='orange', alpha=0.6, label="Actual Implied Volatility")
plt.scatter(df.loc[X_test.index, 'DTE'], y_test_pred, color='blue', alpha=0.6, label="Predicted Implied Volatility")
plt.title("Actual and Predicted Implied Volatility vs. DTE")
plt.xlabel("Days to Expiration (DTE)")
plt.ylabel("Implied Volatility")
plt.legend()
plt.grid(True)
plt.show()

# Prepare data for plotting
actual_series = y_test.reset_index(drop=True)
predicted_series = pd.Series(y_test_pred, index=actual_series.index)

# Plot: Comparison of Actual and Predicted Implied Volatility Over Time
plt.figure(figsize=(10, 6))
plt.plot(actual_series.index, actual_series, 'r-x', label='Actual Values')  # Red line with crosses
plt.plot(predicted_series.index, predicted_series, 'b-*', label='Predicted Values')  # Blue line with stars
plt.xlabel('Index', fontsize=12)
plt.ylabel('Implied Volatility', fontsize=12)
plt.title('Comparison of Actual and Predicted Implied Volatility Over Index', fontsize=14)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

