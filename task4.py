# Task 4: Compute cosine similarity between all items
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from project_utils import load_dataset, choose_text_columns, clean_text, OUTPUT_DIR
import pandas as pd

df, _ = load_dataset()
title_col, description_col, genre_col = choose_text_columns(df)
df[description_col] = df[description_col].fillna("")
combined = (
    df[genre_col].fillna("").astype(str) + " " + df[description_col].astype(str)
    if genre_col else df[description_col].astype(str)
)
stop_words = {"a","an","and","are","as","at","be","but","by","for","from","has","have","he","her","his","in","into","is","it","its","of","on","or","that","the","their","them","there","this","to","was","were","with","who","will"}
texts = combined.apply(lambda x: " ".join(w for w in clean_text(x).split() if w not in stop_words))
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
matrix = vectorizer.fit_transform(texts)
similarity = cosine_similarity(matrix)

similarity_df = pd.DataFrame(similarity, index=df[title_col], columns=df[title_col])
similarity_df.to_csv(OUTPUT_DIR / "cosine_similarity_matrix.csv")
print("COSINE SIMILARITY MATRIX SHAPE:", similarity.shape)
print("Similarity values range from 0 (no shared weighted terms) to 1 (identical direction).")
print("Cosine similarity is used because it compares vector direction and works well with sparse TF-IDF vectors.")
print("Saved: outputs/cosine_similarity_matrix.csv")
