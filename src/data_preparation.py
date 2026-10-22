
import re
import pandas as pd

# Phase 1: Data Preparation

TEXT_COLUMNS = [
    "original_abstract",
    "allam_generated_abstract",
    "jais_generated_abstract",
    "llama_generated_abstract",
    "openai_generated_abstract"
]


def reshape_split(split_data, split_name):
    df = split_data.to_pandas()
    reshaped = df.melt(
        value_vars=TEXT_COLUMNS,
        var_name="source",
        value_name="text"
    )
    reshaped["split"] = split_name
    return reshaped


def reshape_dataset(dataset):
    parts = []
    for split_name, split_data in dataset.items():
        parts.append(reshape_split(split_data, split_name))
    return pd.concat(parts, ignore_index=True)


def add_labels(df):
    df = df.copy()
    df["label"] = df["source"].apply(
        lambda x: "Human" if x == "original_abstract" else "AI"
    )
    return df


def prepare_dataset(dataset):
    df = reshape_dataset(dataset)
    return add_labels(df)


# Phase 2: Exploratory Data Analysis (EDA)
# Use the original texts without preprocessing.

def average_word_length(text):
    words = str(text).split()
    if not words:
        return 0
    return sum(len(word) for word in words) / len(words)


def average_sentence_length(text):
    sentences = re.split(r"[.!؟]+", str(text))
    sentences = [s for s in sentences if s.strip()]
    if not sentences:
        return 0
    return sum(len(s.split()) for s in sentences) / len(sentences)


def calculate_ttr(text):
    words = str(text).split()
    if not words:
        return 0
    return len(set(words)) / len(words)


FUNCTION_WORDS = ["في", "من", "على", "إلى", "عن", "أن", "و", "أو"]


def count_function_words(text):
    words = str(text).split()
    return sum(word in FUNCTION_WORDS for word in words)


def count_punctuation(text):
    marks = ".,!?؛،:؟"
    return sum(char in marks for char in str(text))


TERMS = ["بحث", "دراسة", "نتائج", "تحليل", "بيانات"]


def count_terms(text):
    words = str(text).split()
    return sum(word in TERMS for word in words)


def add_eda_features(df):
    df = df.copy()
    df["avg_word_length"] = df["text"].apply(average_word_length)
    df["avg_sentence_length"] = df["text"].apply(average_sentence_length)
    df["ttr"] = df["text"].apply(calculate_ttr)
    df["function_words"] = df["text"].apply(count_function_words)
    df["punctuation_count"] = df["text"].apply(count_punctuation)
    df["specific_terms"] = df["text"].apply(count_terms)
    return df


# Phase 3: Feature Engineering

def avg_syllables(text):
    words = str(text).split()
    if not words:
        return 0
    counts = [max(1, sum(c in "اويى" for c in word)) for word in words]
    return sum(counts) / len(words)


def count_adjectives(text, mle):
    words = str(text).replace("\\", "").split()
    tags = mle.disambiguate(words)
    count = 0
    for tag in tags:
        if tag.analyses:
            if tag.analyses[0].analysis.get("pos") == "adj":
                count += 1
    return count


def count_singular(text, mle):
    words = str(text).replace("\\", "").split()
    tags = mle.disambiguate(words)
    count = 0
    for tag in tags:
        if tag.analyses:
            if tag.analyses[0].analysis.get("num") == "s":
                count += 1
    return count


def entity_density(text, ner):
    from camel_tools.tokenizers.word import simple_word_tokenize
    words = simple_word_tokenize(str(text))
    if not words:
        return 0
    tags = ner.predict_sentence(words)
    entities = sum(tag.startswith("B-") for tag in tags)
    return entities / len(words)


def add_basic_features(df):
    df = df.copy()
    df["total_characters"] = df["text"].str.len()
    df["avg_syllables"] = df["text"].apply(avg_syllables)
    return df


def add_camel_features(df, mle, ner):
    df = df.copy()
    df["adjectives"] = df["text"].apply(lambda text: count_adjectives(text, mle))
    df["singular_words"] = df["text"].apply(lambda text: count_singular(text, mle))
    df["entity_density"] = df["text"].apply(lambda text: entity_density(text, ner))
    return df
