
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer

# Phase 1: Class Distribution

def plot_classes(df):
    df["label"].value_counts().plot(kind="bar")
    plt.title("Distribution of the Target Variable")
    plt.xlabel("Class")
    plt.ylabel("Number of Texts")
    plt.xticks(rotation=0)
    plt.show()


# Phase 2: Exploratory Data Analysis

# Compare Human and AI
def plot_comparison(df, column):
    human = df[df["label"] == "Human"][column]
    ai = df[df["label"] == "AI"][column]

    plt.boxplot([human, ai], labels=["Human", "AI"])
    plt.title(column)
    plt.ylabel(column)
    plt.show()


# Word Clouds
def plot_wordcloud(df):
    for label in ["Human", "AI"]:
        text = " ".join(df[df["label"] == label]["text"])

        wc = WordCloud(
            font_path="C:/Windows/Fonts/arial.ttf",
            width=800,
            height=400,
            background_color="white"
        ).generate(text)

        plt.imshow(wc)
        plt.axis("off")
        plt.title(label + " Word Cloud")
        plt.show()


# Top 10 Bigrams
def show_bigrams(df):
    for label in ["Human", "AI"]:
        texts = df[df["label"] == label]["text"]

        cv = CountVectorizer(ngram_range=(2, 2))
        counts = cv.fit_transform(texts)

        freq = counts.sum(axis=0).A1
        words = cv.get_feature_names_out()

        result = pd.Series(freq, index=words)
        print(label, "Top 10 Bigrams:")
        print(result.sort_values(ascending=False).head(10))


# Average Function Words
def plot_function_words(df):
    avg = df.groupby("label")["function_words"].mean()

    plt.bar(avg.index, avg.values)
    plt.title("Average Function Words: Human vs AI")
    plt.xlabel("Class")
    plt.ylabel("Average Count")
    plt.show()
