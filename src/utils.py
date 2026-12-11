# Helper functions for the project
import pandas as pd
import numpy as np


# Load CSV data
def load_data(path):
    return pd.read_csv(path)


# Load BERT embeddings
def load_embeddings(path):
    return np.load(path)


# Save results
def save_results(df, path):
    df.to_csv(path, index=False)