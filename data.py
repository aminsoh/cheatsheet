# ##### Pandas #####

import pandas as pd
import numpy as np

# # Read data
df = pd.read_csv('data.csv', parse_dates=['date_col'])
df = pd.read_parquet('data.parquet')
df = pd.read_json('data.json', lines=True)

# # Quick inspection
df.info()
df.describe()
df.dtypes
df.isnull().sum()

# # Filter rows
mask = (df['col_a'] > 0) & (df['col_b'].isin(['x', 'y']))
filtered = df.loc[mask]

# # Group and aggregate
result = df.groupby('category').agg(
    mean_val=('value', 'mean'),
    count=('value', 'count'),
).reset_index()

# # Memory optimization
df['status'] = df['status'].astype('category')
df['int_col'] = pd.to_numeric(df['int_col'], downcast='integer')

# # Pivot table
pivot = df.pivot_table(
    values='metric', index='date', columns='category', aggfunc='mean'
)

# ##### NumPy #####

arr = np.random.randn(1000, 100)
normalized = (arr - arr.mean(axis=0)) / arr.std(axis=0)

mask = arr[:, 0] > 0
indices = np.argsort(arr[:, 0])[-10:]

np.savez_compressed('arrays.npz', train=train_arr, val=val_arr)
loaded = np.load('arrays.npz')
