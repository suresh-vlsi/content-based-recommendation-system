from pathlib import Path
import re
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Use the official Kaggle CSV when supplied; otherwise use the bundled demo catalog.
CANDIDATE_FILES = [
    DATA_DIR / "netflix_titles.csv",
    DATA_DIR / "demo_movies.csv",
]

def load_dataset():
    for path in CANDIDATE_FILES:
        if path.exists():
            df = pd.read_csv(path)
            return df, path.name
    raise FileNotFoundError(
        "Place the Kaggle CSV at data/netflix_titles.csv. "
        "The bundled demo_movies.csv is intended for testing only."
    )

def choose_text_columns(df):
    title_col = "title" if "title" in df.columns else None
    description_col = "description" if "description" in df.columns else None
    genre_col = "listed_in" if "listed_in" in df.columns else (
        "genres" if "genres" in df.columns else None
    )
    if not title_col or not description_col:
        raise ValueError("CSV must contain 'title' and 'description' columns.")
    return title_col, description_col, genre_col

def clean_text(value):
    value = "" if pd.isna(value) else str(value)
    value = value.lower()
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value
