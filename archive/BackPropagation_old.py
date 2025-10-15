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

df = pd.read_pickle(r'C:\Users\wujim\Downloads\ie517-teamproject-main\ie517-teamproject-main\DataProcessing\my_dataframe.pkl')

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

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

import torch.nn as nn


class BPNet(nn.Module):
    def __init__(self, input_size):
        super(BPNet, self).__init__()
        self.fc1 = nn.Linear(input_size, 64) #arbritrary number of features, change as needed
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


input_size = X_train.shape[1]
model = BPNet(input_size)

import torch.optim as optim

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

#store mse for graphing later
train_mse = []
test_mse = []

#training
epochs = 1000
for epoch in range(epochs):
    model.train()  #traiing part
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

        test_targets = []
        test_predictions = []
        for batch_features, batch_targets in test_loader:
            batch_outputs = model(batch_features)
            test_predictions.extend(batch_outputs.numpy())
            test_targets.extend(batch_targets.numpy())
        epoch_test_mse = mean_squared_error(test_targets, test_predictions)

    train_mse.append(epoch_train_mse)
    test_mse.append(epoch_test_mse)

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

import matplotlib.pyplot as plt
import pandas as pd

model.eval()
with torch.no_grad():
    test_targets = []
    test_predictions = []
    for batch_features, batch_targets in test_loader:
        batch_outputs = model(batch_features)
        test_predictions.extend(batch_outputs.numpy().flatten())
        test_targets.extend(batch_targets.numpy().flatten())

if 'QUOTE_DATE' in X_test.columns:
    time_column = pd.to_datetime(X_test['QUOTE_DATE'])
else:
    time_column = pd.date_range(start="2023-01-01", periods=len(test_targets), freq="D")

actual_series = pd.Series(test_targets, index=time_column[:len(test_targets)], name="Actual Values")
predicted_series = pd.Series(test_predictions, index=time_column[:len(test_predictions)], name="Predicted Values")

#show first 30 points only
slice_size = 30
actual_series = actual_series.iloc[:slice_size]
predicted_series = predicted_series.iloc[:slice_size]

#plot
plt.figure(figsize=(10, 6))
plt.plot(actual_series.index, actual_series, 'r-x', label='Actual Values')  # Red line with crosses
plt.plot(predicted_series.index, predicted_series, 'b-*', label='Predicted Values')  # Blue line with stars
plt.xlabel('Time (T)', fontsize=12)
plt.ylabel('Implied Volatility', fontsize=12)
plt.title('Comparison of Actual and Predicted Implied Volatility Over Time', fontsize=14)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



