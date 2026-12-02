# Spotify Music Recommendation — Data Science Project

A content-based music recommender built on a Spotify audio-feature dataset. The
project is organised into three stages: exploratory analysis, reusable
preprocessing, and a KNN recommendation model with proxy evaluation.

The dataset does **not** contain listeners, ratings or play counts. Therefore
this is a content-based recommender: it suggests tracks with similar audio
characteristics rather than predicting what a particular user will like.

## Documentation

Two guides explain the project in more depth:

- **[docs/CONCEPTS.md](docs/CONCEPTS.md)** — the data-science and machine-learning
  ideas: content-based filtering, feature engineering, standardization,
  one-hot encoding, cosine similarity, KNN, proxy evaluation, regression,
  target encoding, K-means, PCA, t-SNE and cold-start handling.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — the code structure, data
  flow, model artifacts, runtime entry points, design invariants and extension
  guide.

In one sentence: the recommender turns each track into a standardized
audio-feature vector, finds near neighbours with cosine distance, and evaluates
itself against artist/genre metadata because no user ratings exist. A separate
supervised model predicts Spotify popularity from audio, release and
artist/genre-history features.

## Dataset

Five CSV files live in `src/data/`:

| File | Grain | Rows | Purpose |
| --- | --- | ---: | --- |
| `data.csv` | one Spotify track | 170,653 | Main modelling catalogue |
| `data_w_genres.csv` | one artist | 28,680 | Artist-level genre tags |
| `data_by_artist.csv` | one artist | 28,680 | Pre-computed artist averages |
| `data_by_genres.csv` | one genre | 2,973 | Pre-computed genre averages |
| `data_by_year.csv` | one release year | 100 | Pre-computed yearly averages |

Track columns include acousticness, danceability, energy, instrumentalness,
liveness, loudness, speechiness, tempo, valence, duration, key, mode, explicit
flag, popularity, artist names, title and Spotify ID. Recordings span 1921–2020
and every track has a unique ID. Repeated titles are legitimate reissues, so
IDs—not titles—are used as keys.

## Project layout

```text
notebooks/
  01_data_exploration.ipynb     # dataset inventory, quality checks, EDA
  02_data_preprocessing.ipynb   # parsing, joins, feature matrix, scaling
  03_model_evaluation.ipynb     # recommendations, proxy metrics, clusters
src/ds_music_reccomendation/
  app.py                        # Streamlit entry point and navigation
  app_pages/                    # Tune finder, My taste, Popularity, Data pages
  data.py                       # dataset loaders and path handling
  features.py                   # shared cleaning/feature pipeline
  recommender.py                # MusicRecommender + artifact save/load
  popularity.py                 # popularity regression models + artifact
  popularity_eda.py             # chart summaries for the data page
  sound_clusters.py             # K-means sound groups and naming
  search.py                     # ranked catalogue search
  spotify.py                    # optional Spotify Web API client
  ui_models.py                  # cached model loaders
  ui_tracks.py                  # artwork and track-card rendering
  train.py                      # CLI: build and persist the recommender
  recommend.py                  # CLI: query the recommender
  evaluate.py                   # CLI: proxy evaluation metrics
src/data/                        # the five CSV files
artifacts/                       # generated models/checkpoints (git-ignored)
docs/
  CONCEPTS.md                   # data-science and ML concepts
  ARCHITECTURE.md               # code structure and data flow
```

The original `test.ipynb` and `process.ipynb` notebooks are kept for reference.

## Setup

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

### Download the dataset

Download the Spotify dataset from the
[Kaggle music recommendation notebook](https://www.kaggle.com/code/vatsalmavani/music-recommendation-system-using-spotify-dataset/notebook),
then place these CSV files in `src/data/` (create the folder if needed):
`data.csv`, `data_w_genres.csv`, `data_by_artist.csv`,
`data_by_genres.csv` and `data_by_year.csv`.

### Install project dependencies

```bash
uv sync
uv run jupyter lab
```

If Jupyter is not available in your environment, install it as a development
tool first:

```bash
uv add --dev jupyter ipykernel
```

The notebooks can be run from the repository root or from `notebooks/`. Run
them in numeric order. Alternatively, call the shared modules from any Python
environment with the dependencies installed.

## Notebooks

### 1. Data exploration

Checks schema, null values, duplicates, artist/time coverage, feature
distributions, correlations, and the pre-computed year/genre/artist summaries.
It establishes that scaling is needed and that genre tags are artist-level and
incomplete.

### 2. Data preprocessing

Documents every transformation used by the scripts:

- drop duplicate track IDs;
- parse stringified artist and genre lists;
- map each track to its primary artist and attach genre tags as weak labels;
- derive `decade`, `duration_min` and `primary_artist`;
- standardize numeric features and one-hot encode `key` and `mode`.

The notebook optionally writes `artifacts/tracks_prepared.csv` and
`artifacts/features.npy` for inspection. The CLI scripts rebuild these from the
raw CSVs so a stale checkpoint cannot affect training.

### 3. Model evaluation

Loads or trains the recommender, inspects example recommendations, computes
genre-overlap and random-baseline metrics, tests sensitivity to `k`, and uses
K-means/PCA to describe six named sound groups built from audio features only. All cells are
executable without manual edits.

## Model

`MusicRecommender` uses `NearestNeighbors` with cosine distance over this
feature vector:

- **Numeric (standardized):** acousticness, danceability, energy,
  instrumentalness, liveness, loudness, speechiness, tempo, valence,
  duration_ms, explicit.
- **Categorical (one-hot):** key, mode.

Titles, IDs, artists, years, popularity and genres are excluded from the
distance calculation. Genres are used only for evaluation because they are
artist-level and missing for about 10% of tracks. The trained artifact contains
the fitted preprocessor, KNN index and a compact catalogue table, so the CLI
does not need to reprocess the CSVs.

## Command-line workflow

All commands use the installed console scripts. If you prefer modules, replace
`ds-music-train` with `python -m ds_music_reccomendation.train`, and likewise
for the other commands.

```bash
# 1. Train and save artifacts/music_recommender.pkl.gz
uv run ds-music-train

# 2. Recommend by track title, optionally disambiguated by artist
uv run ds-music-recommend "Blinding Lights" -k 5
uv run ds-music-recommend "Bohemian Rhapsody" --artist Queen --json

# 3. Recommend by Spotify track ID
uv run ds-music-recommend --song-id 0VjIjW4GlUZAMYd2vXMi3b -k 10

# 4. Evaluate on a sample of genre-tagged tracks
uv run ds-music-evaluate --k 10 --sample-size 500 --output artifacts/metrics.json
```

Useful options:

- `--data-dir` points to a different copy of the CSV files (or set
  `SPOTIFY_DATA_DIR`).
- `--model` selects a different model artifact for `recommend`/`evaluate`.
- `--neighbors` controls the KNN index size at training time; use at least
  `k + 1`.
- `ds-music-evaluate` trains a temporary model if the artifact is missing.

## Streamlit interface

Train the model once if `artifacts/music_recommender.pkl.gz` is not present,
then start the local interface:

```bash
uv run ds-music-train
uv run ds-music-train-popularity
uv run --env-file .env python -m streamlit run src/ds_music_reccomendation/app.py
```

`--env-file .env` passes the Spotify credentials (leave it out if there is no
`.env`). `python -m streamlit` also works where security software blocks
`streamlit.exe`.

Open the **Data and process** page from the app navigation to see the source
datasets, feature groups, recommendation workflow, decade and yearly feature
charts, popularity charts (histogram, box plots by decade and explicit lyrics,
a feature-against-popularity scatter, and correlations across all songs and
within the same year), and six named sound groups (K-means on audio features
only) shown on t-SNE and PCA maps.

Recommendations show cosine similarity as a percentage. Other versions of a
song (same title and main artist, ignoring brackets and text after " - ") are
listed only once, and versions of the starting song are left out.

Enter an `open.spotify.com/track/...` link or Spotify track ID, or search the
dataset by song title and optionally artist. If a track is not in the local
catalogue, the app and CLI can look it up through the Spotify Web API and use
its duration and explicit flag to find approximate matches in the local
catalogue; unavailable audio features are imputed from the training catalogue.
Spotify's supported API does not provide audio features or a recommendations
endpoint, so these fallback matches are less precise than recommendations for
tracks already in the dataset.

To enable the fallback, create a Spotify developer app and set the
`SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` environment variables. Local
catalogue lookups continue to work without Spotify credentials. The Streamlit
app also uses these credentials to show album covers; set them in the process
environment or in `.streamlit/secrets.toml` for a deployment.

### My taste (several liked songs)

Add any number of catalogue songs. Their scaled feature vectors are averaged
into one taste profile, and the catalogue is ranked by cosine similarity to it.
Liked songs, their other versions, and repeated versions of the same song are
left out of the results.

### Popularity prediction

Linear Regression, Random Forest, Gradient Boosting and Extra Trees are compared
with an average baseline using MAE, RMSE and R² on three feature sets: audio
only, audio + year, and audio + year + artist + genre. Artist and genre inputs
describe how their other songs did, overall and around the same date, and are
computed out of fold. The final model is a hit-aware blend of Extra Trees and
Gradient Boosting that gives popular songs more weight. Versions of a song
(matched by main artist and title, ignoring brackets and text after " - ") stay
in one data split, settings are chosen on validation data, and reported metrics
come from a separate test set. Scores shown for catalogue songs come from models
that were not trained on any version of that song. Hits are still underestimated.

## Evaluation approach

There is no supervised ground truth, so the metrics are **proxies**, not user
satisfaction scores:

| Metric | Meaning |
| --- | --- |
| `genre_overlap_at_k` | Fraction of recommendations sharing at least one genre tag with the seed |
| `random_genre_overlap_at_k` | Same statistic for random catalogue tracks |
| `lift_over_random` | Genre consistency relative to chance |
| `same_primary_artist_at_k` | Fraction of neighbours by the same artist (artist is not a model input) |
| `mean_cosine_similarity` | Average closeness of the retrieved neighbours |
| `genre_tag_coverage` | Share of tracks with usable artist genre tags |

With `k=10` and 500 sampled tracks, a typical run reports roughly 28% genre
overlap versus about 7% for random tracks (around 3.8x lift). Run the evaluation
script or notebook for current numbers.

## Limitations and future work

- No personalized feedback exists, so collaborative filtering is not possible.
- Genre tags are noisy and artist-level; low absolute overlap is expected.
- Popularity is intentionally not optimized, and recommendations may include
  obscure or duplicate live/remaster recordings.
- A production system would add listening history, explicit feedback,
  diversity re-ranking, cold-start handling and online A/B testing.
