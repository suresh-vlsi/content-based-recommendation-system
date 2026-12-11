# Task 2: Preprocess text for recommendations
from project_utils import load_dataset, choose_text_columns, clean_text, OUTPUT_DIR

df, source_file = load_dataset()
title_col, description_col, genre_col = choose_text_columns(df)

df[description_col] = df[description_col].fillna("")
if genre_col:
    df[genre_col] = df[genre_col].fillna("")
    df["combined_text"] = df[genre_col].astype(str) + " " + df[description_col].astype(str)
else:
    df["combined_text"] = df[description_col].astype(str)

# Lightweight stopword removal without downloading external resources.
stop_words = {
    "a","an","and","are","as","at","be","but","by","for","from","has","have",
    "he","her","his","in","into","is","it","its","of","on","or","that","the",
    "their","them","there","this","to","was","were","with","who","will"
}
def preprocess(value):
    words = clean_text(value).split()
    return " ".join(word for word in words if word not in stop_words)

df["clean_text"] = df["combined_text"].apply(preprocess)
df.to_csv(OUTPUT_DIR / "cleaned_recommendation_data.csv", index=False)

print("SOURCE FILE:", source_file)
print("TEXT PREPROCESSING COMPLETE")
print(df[[title_col, "clean_text"]].head().to_string(index=False))
print("\nSaved: outputs/cleaned_recommendation_data.csv")
