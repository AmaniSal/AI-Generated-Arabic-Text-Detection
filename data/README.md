# Data Directory

This directory contains the data used in the AI-Generated Arabic Text Detection project.

## raw/

Contains the original, unmodified dataset.

The dataset is obtained from Hugging Face:
`KFUPM-JRCAI/arabic-generated-abstracts`

The raw dataset is downloaded directly in the project notebook using the Hugging Face `datasets` library. Large raw data files are not stored in this GitHub repository.

## processed/

Contains data after reshaping, labeling, and data quality processing.

The processed dataset contains 41,936 text instances:
- 8,388 Human texts
- 33,548 AI-generated texts

Four invalid JAIS-generated entries containing punctuation without actual text were removed during data preparation.

The processed dataset can be reproduced using the code provided in the notebook and `src/data_preparation.py`. Large processed data files are not stored in this GitHub repository.

## external/

This directory is reserved for external data sources that may be used in later stages of the project. No external data is currently used.
