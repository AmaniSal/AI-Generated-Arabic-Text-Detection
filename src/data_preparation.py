import pandas as pd


# Columns containing the original and AI-generated abstracts
TEXT_COLUMNS = [
    "original_abstract",
    "allam_generated_abstract",
    "jais_generated_abstract",
    "llama_generated_abstract",
    "openai_generated_abstract"
]


def reshape_split(split_data, split_name):
    """
    Reshape one dataset split so that each abstract becomes a separate row.
    """
    df = split_data.to_pandas()

    reshaped = df.melt(
        value_vars=TEXT_COLUMNS,
        var_name="source",
        value_name="text"
    )

    reshaped["split"] = split_name

    return reshaped


def reshape_dataset(dataset):
    """
    Reshape all dataset splits and combine them into one DataFrame.
    """
    reshaped_dfs = []

    for split_name, split_data in dataset.items():
        reshaped_dfs.append(
            reshape_split(split_data, split_name)
        )

    return pd.concat(reshaped_dfs, ignore_index=True)


def add_labels(df):
    """
    Label original abstracts as Human and generated abstracts as AI.
    """
    labeled_df = df.copy()

    labeled_df["label"] = labeled_df["source"].apply(
        lambda x: "Human" if x == "original_abstract" else "AI"
    )

    return labeled_df


def remove_invalid_texts(df):
    """
    Remove text entries that contain no Arabic or English letters.
    """
    valid_mask = df["text"].str.contains(
        r"[A-Za-zء-ي]",
        regex=True,
        na=False
    )

    cleaned_df = df[valid_mask].copy()
    cleaned_df.reset_index(drop=True, inplace=True)

    return cleaned_df

def prepare_dataset(dataset):
    """
    Apply the complete data preparation pipeline:
    reshaping, labeling, and removing invalid text entries.
    """
    prepared_data = reshape_dataset(dataset)
    prepared_data = add_labels(prepared_data)
    prepared_data = remove_invalid_texts(prepared_data)

    return prepared_data


