import pandas as pd
import numpy as np
import data_loading

def fix_timestamps(df):
    # Convert 'Time' string column to datetime.time objects
    df['Time'] = pd.to_datetime(df['Time'], format='%H:%M:%S').dt.time
    return df

def convert_to_numeric(df):
    # Convert all columns except 'Time' to numeric, forcing errors to NaN
    cols = df.columns.drop('Time')
    df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')
    return df

def handle_missing_data(df):
    # Apply interpolation only to numeric columns to avoid warnings
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method='linear')
    # Drop rows that still have NaN (usually at the very beginning or end)
    return df.dropna()

def treat_outliers(df, columns):
    """
    Apply IQR capping:
    - Values below lower bound are replaced with lower bound.
    - Values above upper bound are replaced with upper bound.
    """

    for col in columns:
        if df[col].dtype != 'float64' and df[col].dtype != 'int64':
            continue  # skip non-numeric columns

        # Calculate Q1 and Q3
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        # Calculate bounds
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Apply capping
        df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
        df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])

    print("Outliers treated using IQR capping.")
    return df


