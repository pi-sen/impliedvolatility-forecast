import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from sympy.polys.subresultants_qq_zz import final_touches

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

print(df.keys())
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

#Create training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
#Normalize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

class TabularDataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets.values, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]

#Create dataset and DataLoader
train_dataset = TabularDataset(X_train_scaled, y_train)
test_dataset = TabularDataset(X_test_scaled, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

import torch.nn as nn


class BPNet(nn.Module):
    def __init__(self, input_size):
        super(BPNet, self).__init__()
        self.fc1 = nn.Linear(input_size, 128) #arbritrary number of features, change as needed
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.tanh(self.fc1(x))
        x = self.tanh(self.fc2(x))
        x = self.tanh(self.fc3(x))
        x = self.fc4(x)
        return x


input_size = X_train.shape[1]
model = BPNet(input_size)

import torch.optim as optim

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
#store mse for graphing later
train_mse = []
test_mse = []
train_mae = []
test_mae = []
#training
epochs = 200
for epoch in range(epochs):
    model.train()  #training part
    for batch_features, batch_targets in train_loader:
        optimizer.zero_grad()
        batch_outputs = model(batch_features)  #forward pass
        batch_loss = criterion(batch_outputs, batch_targets)  #loss calc
        batch_loss.backward()  #backward pass
        optimizer.step()  #update

    #evaluate
    model.eval()
    with torch.no_grad():
        train_targets = []
        train_predictions = []
        for batch_features, batch_targets in train_loader:
            batch_outputs = model(batch_features)
            train_predictions.extend(batch_outputs.numpy())
            train_targets.extend(batch_targets.numpy())
        epoch_train_mse = mean_squared_error(train_targets, train_predictions)
        epoch_train_mae = mean_absolute_error(train_targets, train_predictions)

        test_targets = []
        test_predictions = []
        for batch_features, batch_targets in test_loader:
            batch_outputs = model(batch_features)
            test_predictions.extend(batch_outputs.numpy())
            test_targets.extend(batch_targets.numpy())
        epoch_test_mse = mean_squared_error(test_targets, test_predictions)
        epoch_test_mae = mean_absolute_error(test_targets, test_predictions)

    train_mse.append(epoch_train_mse)
    test_mse.append(epoch_test_mse)
    train_mae.append(epoch_train_mae)
    test_mae.append(epoch_test_mae)

    # Log progress
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs}: Train MSE = {epoch_train_mse:.6f}, Test MSE = {epoch_test_mse:.6f}")

#ms over epochs
plt.figure(figsize=(10, 6))
plt.plot(range(epochs), train_mse, label='Train MSE', color='blue', linestyle='-')
plt.plot(range(epochs), test_mse, label='Test MSE', color='green', linestyle='--')
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('MSE', fontsize=12)
plt.title('MSE Over Epochs', fontsize=14)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

#mae over epochs
plt.figure(figsize=(10, 6))
plt.plot(range(epochs), train_mae, label='Train MAE', color='blue', linestyle='-')
plt.plot(range(epochs), test_mae, label='Test MAE', color='green', linestyle='--')
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('MAE', fontsize=12)
plt.title('MAE Over Epochs', fontsize=14)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
import pandas as pd

# test_dates = df.loc[test_indices, 'QUOTE_DATE'] #retrieving the quote date from the indexes
# #test_dates = pd.to_datetime(test_dates)
#
# test_dates = test_dates.sort_values(ascending=False)
# print(test_dates[:2000])
model.eval()
with torch.no_grad():
    test_targets = []
    test_predictions = []
    for batch_features, batch_targets in test_loader:
        batch_outputs = model(batch_features)
        test_predictions.extend(batch_outputs.numpy().flatten())
        test_targets.extend(batch_targets.numpy().flatten())

count = range(len(test_predictions))

#show first 30 points only
slice_size = 30
actual_series2 = test_targets[:slice_size]
predicted_series2 = test_predictions[:slice_size]
final_count = count[:slice_size]

#plot
plt.figure(figsize=(10, 6))
plt.plot(final_count, actual_series2, 'r-x', label='Actual Values')  # Red line with crosses
plt.plot(final_count, predicted_series2, 'b-*', label='Predicted Values')  # Blue line with stars
plt.xlabel('Time (T)', fontsize=12)
plt.ylabel('Implied Volatility', fontsize=12)
plt.title('Comparison of Actual and Predicted Implied Volatility Over Time', fontsize=14)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

import pandas as pd

#save mse over epochs
mse_data = {
    'Epoch': list(range(1, epochs + 1)),
    'Train_MSE': train_mse,
    'Test_MSE': test_mse
}
mse_df = pd.DataFrame(mse_data)
mse_df.to_csv("mse_over_epochs.csv", index=False)

#save actual vs predicted
actual_vs_predicted_data = {
    'Time': count,
    'Actual_Values': test_targets,
    'Predicted_Values': test_predictions
}
actual_vs_predicted_df = pd.DataFrame(actual_vs_predicted_data)
actual_vs_predicted_df.to_csv("actual_vs_predicted.csv", index=False)


#plot the actual vs predicted values and show the slope
from sklearn.linear_model import LinearRegression

#data preparation
actual_values = np.array(test_targets).reshape(-1, 1)
predicted_values = np.array(test_predictions).reshape(-1, 1)

#linear regression
regressor = LinearRegression()
regressor.fit(actual_values, predicted_values)

#get slope
slope = regressor.coef_[0][0]
intercept = regressor.intercept_[0]

#create line
x_line = np.linspace(actual_values.min(), actual_values.max(), 100).reshape(-1, 1)
y_line = regressor.predict(x_line)

#plot
plt.figure(figsize=(10, 6))
plt.scatter(actual_values, predicted_values, color='blue', alpha=0.6, label='Data Points')
plt.plot(x_line, y_line, color='red', label=f'Best-Fit Line (Slope: {slope:.4f})')
plt.xlabel('Actual Values', fontsize=12)
plt.ylabel('Predicted Values', fontsize=12)
plt.title('Actual vs. Predicted Values', fontsize=14)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"Slope of the best-fit line: {slope:.4f}")
print(f"Intercept of the best-fit line: {intercept:.4f}")


