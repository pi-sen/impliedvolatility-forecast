import pandas as pd
import numpy as np

file_path = "data/output/Backpropagation/HyperparameterResults.csv"
results_df = pd.read_csv(file_path)

def extract_last_test_mse(value):
        values_list = eval(value)
        return np.array(values_list, dtype=np.float32)[-1]

results_df['last_test_mse'] = results_df['test_mse'].apply(extract_last_test_mse)

smallest_last_mse = results_df['last_test_mse'].min()
best_row = results_df[results_df['last_test_mse'] == smallest_last_mse]

print(f"Smallest last test_mse: {smallest_last_mse}")
print("Best configuration row:")
print(best_row)
