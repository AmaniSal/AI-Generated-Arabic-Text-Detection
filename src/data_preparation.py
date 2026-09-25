import pandas as pd


# ============================================================
# Phase 1: Data Preparation
# ============================================================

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


def prepare_dataset(dataset):
    """
    Prepare the Phase 1 dataset by reshaping the data
    and adding the binary class labels.
    """
    prepared_data = reshape_dataset(dataset)
    prepared_data = add_labels(prepared_data)

    return prepared_data


# ============================================================
# Phase 2: Arabic Text Preprocessing
# ============================================================

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.isri import ISRIStemmer


# Download the Arabic stopword list if it is not already available
try:
    stopwords.words("arabic")
except LookupError:
    nltk.download("stopwords")


# Load the standard Arabic stopword list
ARABIC_STOPWORDS = set(stopwords.words("arabic"))


def remove_invalid_texts(df):
    """
    Remove text entries that contain no Arabic or English letters.
    This cleaning step is performed in Phase 2.
    """
    valid_mask = df["text"].str.contains(
        r"[A-Za-zء-ي]",
        regex=True,
        na=False
    )

    cleaned_df = df[valid_mask].copy()
    cleaned_df.reset_index(drop=True, inplace=True)

    return cleaned_df


def remove_diacritics(text):
    """
    Remove Arabic diacritics (Tashkeel) from text.
    """
    arabic_diacritics = re.compile(
        r"[\u0617-\u061A\u064B-\u0652\u0670]"
    )

    return re.sub(arabic_diacritics, "", str(text))


def normalize_arabic(text):
    """
    Normalize Arabic text by standardizing common Arabic characters,
    removing tatweel and non-Arabic characters, and normalizing spaces.
    """
    text = str(text)

    # Remove tatweel
    text = re.sub(r"ـ", "", text)

    # Normalize different forms of Alif
    text = re.sub(r"[إأآٱ]", "ا", text)

    # Normalize Alif Maqsura to Ya
    text = re.sub(r"ى", "ي", text)

    # Remove non-Arabic characters
    text = re.sub(
        r"[^\u0621-\u063A\u0641-\u064A\s]",
        " ",
        text
    )

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Normalize the stopword list using the same normalization
# applied to the dataset
NORMALIZED_STOPWORDS = {
    normalize_arabic(word)
    for word in ARABIC_STOPWORDS
}


def remove_stopwords(text):
    """
    Remove common Arabic stopwords from text.
    """
    words = str(text).split()

    filtered_words = [
        word
        for word in words
        if word not in NORMALIZED_STOPWORDS
    ]

    return " ".join(filtered_words)


# Initialize the ISRI Arabic stemmer
STEMMER = ISRIStemmer()


def stem_arabic_text(text):
    """
    Apply ISRI stemming to Arabic words.
    """
    words = str(text).split()

    stemmed_words = [
        STEMMER.stem(word)
        for word in words
    ]

    return " ".join(stemmed_words)


def preprocess_arabic_text(text):
    """
    Apply the complete Phase 2 Arabic preprocessing pipeline:
    diacritics removal, normalization, stopword removal,
    and ISRI stemming.
    """
    text = remove_diacritics(text)
    text = normalize_arabic(text)
    text = remove_stopwords(text)
    text = stem_arabic_text(text)

    return text


def add_processed_text(df):
    """
    Remove invalid text entries, preserve the original valid text,
    and create a separate processed_text column.
    """
    processed_df = remove_invalid_texts(df)

    processed_df["processed_text"] = processed_df["text"].apply(
        preprocess_arabic_text
    )

    return processed_df
