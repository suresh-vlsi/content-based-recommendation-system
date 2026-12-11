# Task 3: Convert item text into TF-IDF vectors
from sklearn.feature_extraction.text import TfidfVectorizer
from project_utils import load_dataset, choose_text_columns, clean_text, OUTPUT_DIR
import pandas as pd

df, _ = load_dataset()
title_col, description_col, genre_col = choose_text_columns(df)
df[description_col] = df[description_col].fillna("")
if genre_col:
    combined = df[genre_col].fillna("").astype(str) + " " + df[description_col].astype(str)
else:
    combined = df[description_col].astype(str)

stop_words = {
    "a","an","and","are","as","at","be","but","by","for","from","has","have",
    "he","her","his","in","into","is","it","its","of","on","or","that","the",
    "their","them","there","this","to","was","were","with","who","will"
}
texts = combined.apply(lambda x: " ".join(w for w in clean_text(x).split() if w not in stop_words))

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(texts)
print("TF-IDF MATRIX SHAPE:", tfidf_matrix.shape)
print("VOCABULARY SIZE:", len(vectorizer.get_feature_names_out()))

# Store the fitted matrix and feature names for the next task.
from scipy.sparse import save_npz
save_npz(OUTPUT_DIR / "tfidf_matrix.npz", tfidf_matrix)
pd.Series(vectorizer.get_feature_names_out()).to_csv(
    OUTPUT_DIR / "tfidf_vocabulary.csv", index=False, header=["feature"]
)
print("Saved: outputs/tfidf_matrix.npz")
