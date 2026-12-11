# Assignment 20 – Building & Deploying a Recommendation System

## Project
A content-based movie and TV recommendation application using Pandas, Scikit-learn,
TF-IDF, cosine similarity and Streamlit.

## Dataset requirement — important
Recommended Kaggle dataset: **Netflix Movies and TV Shows** by Shivam Bansal:
https://www.kaggle.com/datasets/shivamb/netflix-shows

Expected CSV file: `netflix_titles.csv`
Required columns: `title`, `description`; the app also uses `listed_in` when present.

Place the downloaded Kaggle CSV here:
`data/netflix_titles.csv`

A small `data/demo_movies.csv` is included only so you can test the code and Streamlit
interface immediately. It is a hand-built demonstration catalog, NOT the Kaggle dataset.
For the final assignment submission and dataset attribution, download the Kaggle CSV
and place it in `data/netflix_titles.csv`. The application automatically prefers
`netflix_titles.csv` when it exists.

The commonly distributed Kaggle snapshot contains Netflix movies and TV shows and
has columns such as show_id, type, title, director, cast, country, release_year,
listed_in and description. It is a historical catalog snapshot, not a live catalog.

## Project structure

- `task1.py` — load and understand dataset
- `task2.py` — clean text and save clean_text
- `task3.py` — TF-IDF vectorization
- `task4.py` — cosine similarity matrix
- `task5.py` — recommendation function and three sample tests
- `app.py` — Streamlit user interface
- `requirements.txt` — dependencies
- `render.yaml` — Render deployment configuration
- `data/` — demo CSV and location for Kaggle CSV
- `outputs/` — generated CSV and matrix outputs

## Run locally in Ubuntu WSL

```bash
cd /mnt/c/Users/Lenovo/GenAI-Task20-Content-Based-Recommender
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the assignment tasks:

```bash
for i in {1..5}; do
    echo "========== TASK $i =========="
    python3 task$i.py
done
```

Run the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (normally http://localhost:8501).

## GitHub setup

```bash
git init
git add .
git commit -m "Build content-based recommendation system"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/content-based-recommendation-system.git
git push -u origin main
```

Create an empty public repository on GitHub first, then replace `YOUR_GITHUB_USERNAME`
with your GitHub username. Do not commit virtual environments or secret credentials.

## Render deployment

1. Push the project to GitHub.
2. Sign in to https://render.com/ and connect GitHub.
3. Create a new **Web Service** and select the repository.
4. Runtime: Python.
5. Build command: `pip install -r requirements.txt`
6. Start command:
   `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
7. Deploy and open the generated Render URL.
8. Test multiple titles and confirm recommendations appear.

The included `render.yaml` can also be used as a deployment blueprint.

## Method

1. Load title, genre and description fields.
2. Fill missing text with empty strings.
3. Lowercase text, remove punctuation/special characters and common stopwords.
4. Combine genre and description into a single text feature.
5. Convert text to TF-IDF vectors with unigrams and bigrams.
6. Calculate pairwise cosine similarity.
7. Exclude the selected item and return the top-N most similar items.

Cosine similarity compares vector direction and is suitable for sparse TF-IDF vectors.
This project is content-based; it does not implement collaborative filtering.
