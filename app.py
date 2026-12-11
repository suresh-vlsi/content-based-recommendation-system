import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from project_utils import load_dataset, choose_text_columns, clean_text

st.set_page_config(page_title="Movie & TV Recommendations", page_icon="🎬", layout="centered")
st.title("🎬 Content-Based Recommendation System")
st.caption("Find titles with similar genres and story descriptions.")

@st.cache_data
def prepare_data():
    df, source_file = load_dataset()
    title_col, description_col, genre_col = choose_text_columns(df)
    df = df.dropna(subset=[title_col]).drop_duplicates(subset=[title_col]).reset_index(drop=True)
    df[description_col] = df[description_col].fillna("")
    if genre_col:
        combined = df[genre_col].fillna("").astype(str) + " " + df[description_col].astype(str)
    else:
        combined = df[description_col].astype(str)
    stop_words = {"a","an","and","are","as","at","be","but","by","for","from","has","have","he","her","his","in","into","is","it","its","of","on","or","that","the","their","them","there","this","to","was","were","with","who","will"}
    texts = combined.apply(lambda x: " ".join(w for w in clean_text(x).split() if w not in stop_words))
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    similarity = cosine_similarity(matrix)
    return df, source_file, title_col, description_col, similarity

try:
    df, source_file, title_col, description_col, similarity = prepare_data()
except Exception as exc:
    st.error(f"Could not load recommendation data: {exc}")
    st.stop()

st.info(f"Loaded **{len(df):,} titles** from `{source_file}`.")
selected = st.selectbox("Choose a movie or TV show", df[title_col].tolist())
top_n = st.slider("Number of recommendations", min_value=1, max_value=10, value=5)

if st.button("Generate recommendations", type="primary"):
    item_index = df.index[df[title_col] == selected][0]
    scores = sorted(enumerate(similarity[item_index]), key=lambda pair: pair[1], reverse=True)
    results = [(idx, score) for idx, score in scores if idx != item_index][:top_n]
    st.subheader("Recommended titles")
    for rank, (idx, score) in enumerate(results, start=1):
        row = df.iloc[idx]
        with st.container(border=True):
            st.markdown(f"**{rank}. {row[title_col]}**")
            if "listed_in" in df.columns:
                st.caption(str(row.get("listed_in", "")))
            st.write(row[description_col])
            st.caption(f"Content similarity: {score:.3f}")

with st.expander("How does this work?"):
    st.write("The app combines genre and description text, cleans it, converts it into TF-IDF vectors, and ranks other titles by cosine similarity. It is content-based; it does not use user ratings or collaborative filtering.")
