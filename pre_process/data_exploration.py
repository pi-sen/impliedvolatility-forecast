import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

df = pd.read_pickle("data/input/my_dataframe.pkl")

# Strip leading and trailing spaces from column names
df.columns = df.columns.str.strip()

# Remove brackets and commas from column names
df.columns = df.columns.str.replace(r'[\[\],]', '', regex=True).str.strip()

# Print cleaned column names
#print(df.columns.tolist())


# Convert columns to appropriate types
df['QUOTE_DATE'] = pd.to_datetime(df['QUOTE_DATE'])
df['EXPIRE_DATE'] = pd.to_datetime(df['EXPIRE_DATE'])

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

# Create subplots for various graphs
fig, axes = plt.subplots(3, 3, figsize=(14, 11))  # 3 rows, 3 columns

# Set font sizes
title_fontsize = 8
label_fontsize = 6
tick_fontsize = 6

# C_IV Distribution
axes[0, 0].hist(df['C_IV'], bins=50, color='blue', alpha=0.7)
axes[0, 0].set_title('C_IV Distribution', fontsize=title_fontsize)
axes[0, 0].set_xlabel('C_IV', fontsize=label_fontsize)
axes[0, 0].set_ylabel('Frequency', fontsize=label_fontsize)
axes[0, 0].tick_params(axis='both', labelsize=tick_fontsize)

# Log-Transformed C_IV Distribution
axes[0, 1].hist(df['log_C_IV'], bins=50, color='green', alpha=0.7)
axes[0, 1].set_title('Log-Transformed C_IV', fontsize=title_fontsize)
axes[0, 1].set_xlabel('log(C_IV)', fontsize=label_fontsize)
axes[0, 1].set_ylabel('Frequency', fontsize=label_fontsize)
axes[0, 1].tick_params(axis='both', labelsize=tick_fontsize)

# P_IV Distribution
axes[0, 2].hist(df['P_IV'], bins=50, color='red', alpha=0.7)
axes[0, 2].set_title('P_IV Distribution', fontsize=title_fontsize)
axes[0, 2].set_xlabel('P_IV', fontsize=label_fontsize)
axes[0, 2].set_ylabel('Frequency', fontsize=label_fontsize)
axes[0, 2].tick_params(axis='both', labelsize=tick_fontsize)

# C_VOLUME Distribution
axes[1, 0].hist(df['C_VOLUME'], bins=50, color='purple', alpha=0.7)
axes[1, 0].set_title('C_VOLUME Distribution', fontsize=title_fontsize)
axes[1, 0].set_xlabel('C_VOLUME', fontsize=label_fontsize)
axes[1, 0].set_ylabel('Frequency', fontsize=label_fontsize)
axes[1, 0].tick_params(axis='both', labelsize=tick_fontsize)

# Log-Transformed C_VOLUME
axes[1, 1].hist(df['log_C_VOLUME'], bins=50, color='orange', alpha=0.7)
axes[1, 1].set_title('Log-Transformed C_VOLUME', fontsize=title_fontsize)
axes[1, 1].set_xlabel('log(C_VOLUME)', fontsize=label_fontsize)
axes[1, 1].set_ylabel('Frequency', fontsize=label_fontsize)
axes[1, 1].tick_params(axis='both', labelsize=tick_fontsize)

# Moneyness Distribution
axes[1, 2].hist(df['Moneyness'], bins=50, color='cyan', alpha=0.7)
axes[1, 2].set_title('Moneyness Distribution', fontsize=title_fontsize)
axes[1, 2].set_xlabel('Moneyness', fontsize=label_fontsize)
axes[1, 2].set_ylabel('Frequency', fontsize=label_fontsize)
axes[1, 2].tick_params(axis='both', labelsize=tick_fontsize)

# C_IV vs. Strike Price
axes[2, 0].scatter(df['STRIKE'], df['C_IV'], alpha=0.5, color='blue')
axes[2, 0].set_title('C_IV vs. Strike Price', fontsize=title_fontsize)
axes[2, 0].set_xlabel('STRIKE', fontsize=label_fontsize)
axes[2, 0].set_ylabel('C_IV', fontsize=label_fontsize)
axes[2, 0].tick_params(axis='both', labelsize=tick_fontsize)

# C_IV vs. DTE
axes[2, 1].scatter(df['DTE'], df['C_IV'], alpha=0.5, color='green')
axes[2, 1].set_title('C_IV vs. DTE', fontsize=title_fontsize)
axes[2, 1].set_xlabel('DTE', fontsize=label_fontsize)
axes[2, 1].set_ylabel('C_IV', fontsize=label_fontsize)
axes[2, 1].tick_params(axis='both', labelsize=tick_fontsize)

# P_IV vs. Moneyness
axes[2, 2].scatter(df['Moneyness'], df['P_IV'], alpha=0.5, color='red')
axes[2, 2].set_title('P_IV vs. Moneyness', fontsize=title_fontsize)
axes[2, 2].set_xlabel('Moneyness', fontsize=label_fontsize)
axes[2, 2].set_ylabel('P_IV', fontsize=label_fontsize)
axes[2, 2].tick_params(axis='both', labelsize=tick_fontsize)

# Adjust layout to prevent overlap and make text fit
plt.tight_layout()
plt.show()

#Dataframe Correlations
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()

# Plot the heatmap
plt.figure(figsize=(14, 12))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm', cbar=True)
plt.title("Correlation Matrix Heatmap", fontsize=12)
plt.xticks(fontsize=6, rotation=45)
plt.yticks(fontsize=6, rotation=0)
plt.show()

#print(df.columns)




