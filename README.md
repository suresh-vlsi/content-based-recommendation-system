# Content-Based Recommendation System

A content-based movie and TV show recommendation application built with **Python, Pandas, Scikit-learn, TF-IDF, cosine similarity, and Streamlit**.

The application recommends Netflix titles with similar genre and description text. It is an end-to-end project covering dataset inspection, text preprocessing, feature extraction, similarity computation, a simple user interface, GitHub version control, and Render deployment.

## Live Project

- **Live application:** https://content-based-recommendation-system-71i7.onrender.com
- **GitHub repository:** https://github.com/suresh-vlsi/content-based-recommendation-system
- **Dataset source:** [Netflix Movies and TV Shows – Kaggle](https://www.kaggle.com/datasets/shivamb/netflix-shows)

> The deployed service uses Render's Free instance. Free instances can spin down after inactivity, so the first request after a period of inactivity may take longer to load.

## Features

- Loads the Netflix Movies and TV Shows dataset.
- Combines genre information and title descriptions for content analysis.
- Handles missing text values.
- Converts text to lowercase and removes punctuation, special characters, and common stopwords.
- Creates TF-IDF features using unigrams and bigrams.
- Computes cosine similarity between titles.
- Recommends the top-N most similar titles for a selected movie or TV show.
- Displays recommendation titles, genres, descriptions, and similarity scores in a Streamlit interface.

## Dataset

This project uses the **Netflix Movies and TV Shows** dataset by Shivam Bansal on Kaggle.

The dataset used for the project contains **8,807 rows and 12 columns**. Relevant fields include:

| Column | Purpose |
|---|---|
| `show_id` | Dataset identifier |
| `type` | Movie or TV Show |
| `title` | Item title |
| `listed_in` | Genre/category information |
| `description` | Text description used for recommendations |

Other dataset columns include director, cast, country, date added, release year, rating, and duration.

The dataset is a historical catalog snapshot and should not be interpreted as a live list of titles currently available on Netflix.

The repository includes:
- `data/netflix_titles.csv` — Kaggle dataset used by the application.
- `data/demo_movies.csv` — small demonstration dataset for quick local testing.

The application automatically prefers `netflix_titles.csv` when it is present. Otherwise, it uses `demo_movies.csv`.

## How the Recommendation System Works

1. **Load data:** Read the CSV file with Pandas.
2. **Select text features:** Use `listed_in` and `description`.
3. **Preprocess text:** Fill missing text with empty strings, convert to lowercase, remove punctuation and special characters, and remove common stopwords.
4. **Combine text:** Join genre information and description into one text field.
5. **TF-IDF vectorization:** Convert the cleaned text into numerical feature vectors. The project uses up to 5,000 features and an n-gram range of `(1, 2)`.
6. **Cosine similarity:** Compare the direction of TF-IDF vectors to estimate textual similarity between titles.
7. **Recommend titles:** Exclude the selected title, sort the remaining titles by similarity score, and display the top-N results.

This is a **content-based recommendation system**. It uses item metadata and descriptions; it does not use user ratings, user histories, or collaborative filtering.

### Understanding similarity scores

Cosine similarity indicates how similar two TF-IDF vectors are. A higher score means the titles have more similar weighted text features. It is not a measure of recommendation accuracy, audience preference, or model prediction confidence.

## Project Structure

```text
content-based-recommendation-system/
├── app.py
├── project_utils.py
├── task1.py
├── task2.py
├── task3.py
├── task4.py
├── task5.py
├── requirements.txt
├── render.yaml
├── README.md
├── .gitignore
├── data/
│   ├── netflix_titles.csv
│   └── demo_movies.csv
└── outputs/
    └── (generated task outputs; excluded from Git)
```

## Assignment Tasks

| Script | Description |
|---|---|
| `task1.py` | Load and understand the dataset |
| `task2.py` | Preprocess text and create the `clean_text` column |
| `task3.py` | Apply TF-IDF vectorization |
| `task4.py` | Compute and save the cosine similarity matrix |
| `task5.py` | Build and test the recommendation function with at least three titles |
| `app.py` | Run the Streamlit recommendation interface |

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/suresh-vlsi/content-based-recommendation-system.git
cd content-based-recommendation-system
```

### 2. Create and activate a virtual environment

**Ubuntu / WSL:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the assignment tasks

**Ubuntu / WSL:**

```bash
for i in {1..5}; do
    echo "========== TASK $i =========="
    python task$i.py
done
```

**Windows PowerShell:**

```powershell
1..5 | ForEach-Object {
    Write-Host "========== TASK $_ =========="
    python "task$_.py"
}
```

The scripts generate task outputs under the `outputs/` directory.

### 5. Start the Streamlit application

```bash
streamlit run app.py
```

Open the local address printed by Streamlit, usually:

http://localhost:8501

Choose a movie or TV show, select the number of recommendations, and click **Generate recommendations**.

## Deployment on Render

The application is deployed as a Render Web Service connected to this GitHub repository.

| Render setting | Value |
|---|---|
| Runtime | Python 3 |
| Branch | `main` |
| Root directory | Blank (repository root) |
| Build command | `pip install -r requirements.txt` |
| Start command | `streamlit run app.py --server.port $PORT --server.address 0.0.0.0` |
| Instance | Free |

Render requires a web service to listen on `0.0.0.0` and use the port provided through the `PORT` environment variable. See the [Render Web Services documentation](https://render.com/docs/web-services).

### Deployment workflow

1. Push project changes to the `main` branch on GitHub.
2. Render detects the connected repository update and starts a deployment.
3. Render installs the packages listed in `requirements.txt`.
4. Render starts the Streamlit application using the configured start command.
5. Open the public application URL and test recommendations.

## Technologies Used

- **Python** — application and task scripts
- **Pandas** — dataset loading and preprocessing
- **Scikit-learn** — TF-IDF vectorization and cosine similarity
- **Streamlit** — interactive web interface
- **Git and GitHub** — version control and source hosting
- **Render** — application deployment

## Limitations

- Recommendations depend on the quality and coverage of genre and description text.
- Similarity scores measure text similarity, not whether a user will like a recommended title.
- The system does not use user-specific preferences, ratings, or collaborative filtering.
- Similar titles can share words without having identical themes or meanings.
- The dataset is a historical snapshot and may not reflect current Netflix availability.
- The free Render instance may take time to respond after inactivity.

## Author

**Suresh Kumar**

- GitHub: [@suresh-vlsi](https://github.com/suresh-vlsi)

---

*Project completed as Assignment 20: Building & Deploying a Recommendation System.*
