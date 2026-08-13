import pandas as pd

def load_dataset(file_path):
    # Load the dataset using tab as separator
    df = pd.read_csv(file_path, sep='\t')

    # Remove all columns that start with "Unnamed"
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # Clean special characters from headers and remove extra whitespace
    df.columns = df.columns.str.replace('', '').str.strip()

    return df
