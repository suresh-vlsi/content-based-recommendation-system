# Task 5: Recommendation function and test with three items
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from project_utils import load_dataset, choose_text_columns, clean_text

df, _ = load_dataset()
title_col, description_col, genre_col = choose_text_columns(df)
df = df.dropna(subset=[title_col]).drop_duplicates(subset=[title_col]).reset_index(drop=True)
df[description_col] = df[description_col].fillna("")
combined = (
    df[genre_col].fillna("").astype(str) + " " + df[description_col].astype(str)
    if genre_col else df[description_col].astype(str)
)
stop_words = {"a","an","and","are","as","at","be","but","by","for","from","has","have","he","her","his","in","into","is","it","its","of","on","or","that","the","their","them","there","this","to","was","were","with","who","will"}
texts = combined.apply(lambda x: " ".join(w for w in clean_text(x).split() if w not in stop_words))
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(texts)
similarity = cosine_similarity(tfidf_matrix)

def recommend(item_name, top_n=5):
    matches = df.index[df[title_col].str.casefold() == item_name.casefold()].tolist()
    if not matches:
        # Allow partial title lookup if the exact name is not supplied.
        matches = df.index[df[title_col].str.contains(item_name, case=False, na=False)].tolist()
    if not matches:
        return pd.DataFrame(columns=["title", "similarity"])
    item_index = matches[0]
    scores = list(enumerate(similarity[item_index]))
    scores = sorted(scores, key=lambda pair: pair[1], reverse=True)
    scores = [(idx, score) for idx, score in scores if idx != item_index][:top_n]
    return pd.DataFrame({
        "title": [df.loc[idx, title_col] for idx, _ in scores],
        "similarity": [round(float(score), 4) for _, score in scores]
    })

import pandas as pd
for sample in df[title_col].head(3):
    print(f"\nRECOMMENDATIONS FOR: {sample}")
    print(recommend(sample, top_n=5).to_string(index=False))
