# Architecture and data flow

This document explains how the repository is organized, how data moves through
it, and where to make changes. For the underlying data-science ideas, read
[CONCEPTS.md](CONCEPTS.md).

- [1. High-level view](#1-high-level-view)
- [2. Repository map](#2-repository-map)
- [3. Data assets](#3-data-assets)
- [4. Runtime flows](#4-runtime-flows)
- [5. Model artifacts](#5-model-artifacts)
- [6. Entry points](#6-entry-points)
- [7. Streamlit application](#7-streamlit-application)
- [8. Design invariants](#8-design-invariants)
- [9. Testing](#9-testing)
- [10. Extension guide](#10-extension-guide)

## 1. High-level view

Tune finder is a small Python package with three kinds of consumers:

1. **Notebooks** for exploration and explanation.
2. **Command-line scripts** for training, recommending and evaluating.
3. **A Streamlit app** for interactive exploration and recommendations.

The package is split by responsibility:

```mermaid
flowchart TD
    CSV["src/data/*.csv"] --> DATA["data.py<br/>loaders + paths"]
    DATA --> FEATURES["features.py<br/>cleaning + preprocessing"]
    FEATURES --> REC["recommender.py<br/>KNN recommender"]
    FEATURES --> POP["popularity.py<br/>regression models"]
    REC --> ART1["artifacts/music_recommender.pkl.gz"]
    POP --> ART2["artifacts/popularity_model.pkl.gz"]
    ART1 --> CLI1["train / recommend / evaluate"]
    ART2 --> CLI2["train popularity"]
    ART1 --> UI["Streamlit app"]
    ART2 --> UI
    DATA --> UI
    SPOTIFY["spotify.py<br/>optional Web API client"] --> UI
    SEARCH["search.py<br/>ranked catalogue search"] --> UI
    CLUSTERS["sound_clusters.py<br/>K-means + naming"] --> UI
    EDA["popularity_eda.py<br/>chart summaries"] --> UI
```

The recommender and popularity predictor are independent. The app loads both,
but neither model feeds the other. This keeps recommendation quality and
popularity prediction as separate concerns.

## 2. Repository map

```text
.
├── README.md                     # Setup, usage and project overview
├── docs/
│   ├── CONCEPTS.md               # Data-science and ML concepts
│   └── ARCHITECTURE.md           # This file
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_model_evaluation.ipynb
├── src/
│   ├── data/                     # Five Spotify CSV files
│   └── ds_music_reccomendation/
│       ├── __init__.py
│       ├── app.py                # Streamlit entry point + navigation
│       ├── app_pages/
│       │   ├── data_story.py     # Data/process, EDA and cluster maps
│       │   ├── popularity_page.py # Popularity predictions and results
│       │   └── taste_profile.py  # Multi-song taste recommendations
│       ├── data.py               # CSV loading and path resolution
│       ├── features.py           # Cleaning and shared preprocessing
│       ├── recommender.py        # MusicRecommender, save/load
│       ├── popularity.py         # PopularityPredictor, splits and models
│       ├── popularity_eda.py     # Small chart/table summaries
│       ├── sound_clusters.py     # K-means sound groups
│       ├── search.py             # Tiered catalogue search
│       ├── spotify.py            # Spotify Web API client
│       ├── ui_models.py          # Cached model loaders
│       ├── ui_tracks.py          # Spotify client, artwork and track cards
│       ├── train.py              # CLI: train recommender
│       ├── recommend.py          # CLI: query recommender
│       ├── evaluate.py           # CLI: proxy evaluation
│       └── assets/               # App logo
├── tests/                        # Pytest suite
└── artifacts/                    # Generated models (git-ignored)
```

`recommend.py` and the original `test.ipynb` / `process.ipynb` notebooks are
kept for reference and CLI use.

### Module responsibilities

| Module | Owns | Does not own |
| --- | --- | --- |
| `data.py` | File paths, environment variable lookup, CSV reading | Cleaning or modelling |
| `features.py` | Column definitions, list parsing, derived columns, preprocessing pipeline | Model fitting, evaluation |
| `recommender.py` | KNN index, recommendation logic, version de-duplication, artifact I/O | Data loading, UI |
| `popularity.py` | Grouped splits, regression candidates, target encoding, metrics, popularity artifact | Recommendation ranking |
| `sound_clusters.py` | K-means, cluster naming, group profiles | Recommendation or popularity |
| `search.py` | Normalization, tiered matching, result de-duplication | Display |
| `spotify.py` | Authentication, track lookup, bulk fallback | Matching policy |
| `popularity_eda.py` | Chart-ready summaries (histogram, box stats, correlations) | Plot rendering |
| `ui_models.py` / `ui_tracks.py` | Streamlit caching, artwork, cards | Model logic |
| `app_pages/` | Page composition and user interaction | Reusable model internals |

The separation matters: the same `features.py` definitions are used by the
recommender, the popularity model and the notebooks. Changing a feature name or
preprocessing step in one place changes it consistently everywhere.

## 3. Data assets

### Inputs

All input paths resolve through `data.resolve_data_dir()` in this order:

1. an explicit `data_dir` argument;
2. the `SPOTIFY_DATA_DIR` environment variable;
3. `src/data/` inside the repository.

`read_dataset()` raises a clear `FileNotFoundError` with setup instructions if a
file is missing. The loaders expose each file individually and as a dictionary
through `load_all()`.

### Generated files

| Path | Written by | Contains |
| --- | --- | --- |
| `artifacts/music_recommender.pkl.gz` | `ds-music-train` / `MusicRecommender.save()` | Metadata, fitted preprocessor, KNN index |
| `artifacts/popularity_model.pkl.gz` | `ds-music-train-popularity` / `PopularityPredictor.save()` | Fitted models, metrics, importances, catalogue scores, ranges |
| `artifacts/metrics.json` | `ds-music-evaluate --output ...` | Optional evaluation output |
| `artifacts/tracks_prepared.csv` | Notebook 02 (optional) | Prepared track table for inspection |
| `artifacts/features.npy` | Notebook 02 (optional) | Saved feature matrix for inspection |

Artifacts are implementation details, not source data. They are rebuilt from the
CSVs and should not be committed.

## 4. Runtime flows

### 4.1 Train the recommender

```text
ds-music-train
  -> data.load_tracks()
  -> data.load_artist_genres()
  -> MusicRecommender(n_neighbors=21, metric="cosine")
  -> fit():
       features.prepare_tracks()
       features.build_preprocessor()
       fit_transform(feature columns)
       NearestNeighbors(algorithm="brute").fit(matrix)
  -> save() -> gzip + pickle
```

Key detail: the artifact stores the **fitted** preprocessor, so the CLI and app
never need to reproduce the CSV cleaning and scaling steps at query time.

### 4.2 Recommend from the catalogue

```text
ds-music-recommend "Title" --artist "Artist"
  -> MusicRecommender.load()
  -> find_track_index(): case-insensitive exact match, then fuzzy suggestions
  -> recommend_by_index()
  -> transform seed features with the saved preprocessor
  -> scan nearest neighbours
  -> skip the seed's song group
  -> return result frame with distance and similarity
```

`recommend_by_indices()` follows the same path but first averages the transformed
vectors of all liked songs.

`recommend_by_id()` skips title matching and looks up the 22-character Spotify
track ID directly.

`recommend_from_spotify_track()` builds a row containing only metadata, lets the
preprocessor impute the missing audio features, then uses the same
`_closest_unique()` path.

### 4.3 Taste profile

```text
My taste page
  -> SongSearch.find()
  -> user adds IDs to st.session_state["liked_ids"]
  -> MusicRecommender.recommend_by_indices()
       mean of liked feature vectors = profile
       full-catalogue neighbour scan
       skip every liked song group
       keep one version per song
  -> render cards + optional artwork
```

Session state keeps the user's list stable across Streamlit reruns. The profile
is rebuilt on demand; nothing is persisted between sessions.

### 4.4 Evaluate

```text
ds-music-evaluate
  -> load artifact, or train a temporary model if it is missing
  -> attach genres if necessary
  -> sample query tracks that have genre tags
  -> retrieve k+1 neighbours
  -> exclude the query itself
  -> compare with a random-track baseline
  -> print metrics and optionally write JSON
```

The evaluation does not modify the artifact.

### 4.5 Train popularity models

```text
ds-music-train-popularity
  -> data.load_tracks(), data.load_artist_genres()
  -> PopularityPredictor.fit()
       prepare_tracks()
       split_tracks() with GroupShuffleSplit on song groups
       for each feature set:
         for each candidate model:
           fit on train, score on validation
           refit on train+validation, score on test
       _training_record() / GroupKFold for out-of-fold summaries
       _score_catalogue() for per-song scores
       calibrate likely range on non-test songs
  -> save() -> gzip + pickle
```

### 4.6 Predict popularity in the app

```text
Popularity page
  -> load_popularity_model()
  -> search_song() or custom form
  -> predictor.catalogue_.loc[id] for catalogue songs
     or predictor.predict(row, features) for custom songs
  -> predictor.likely_range()
  -> show step-by-step feature-set scores, accuracy tables and importances
```

Catalogue scores are prefetched during training, so the page does not need to
re-run the models for every view. Custom songs are scored on demand.

### 4.7 Data and process page

```text
Data and process page
  -> read all five CSVs
  -> popularity_eda summaries (histogram, boxes, correlations, sample)
  -> SoundClusters.fit(data.csv)
  -> PCA on a fixed song sample
  -> t-SNE on genre averages
  -> Plotly / Streamlit charts
```

The expensive objects (source data, clusters, projections) are cached with
Streamlit decorators. The page is read-only with respect to artifacts.

## 5. Model artifacts

Both artifacts are gzip-compressed pickle files with an explicit schema version.

### Recommender payload

```python
{
    "version": 1,
    "config": {"n_neighbors": ..., "metric": ...},
    "tracks": DataFrame,          # compact catalogue, stored columns only
    "preprocessor": ColumnTransformer,
    "model": NearestNeighbors,
    "feature_columns": [...],
}
```

### Popularity payload

```python
{
    "version": 3,
    "state": PopularityPredictor.__dict__,  # models, metrics, importances, catalogue, ranges
}
```

Version checks turn a stale artifact into a clear error instead of a confusing
shape mismatch. When changing the artifact schema, bump `ARTIFACT_VERSION` and
retrain.

## 6. Entry points

### Console scripts (installed by `pyproject.toml`)

| Command | Module | Purpose |
| --- | --- | --- |
| `ds-music-train` | `train.py` | Train and save the recommender |
| `ds-music-train-popularity` | `popularity.py` | Train and save popularity models |
| `ds-music-recommend` | `recommend.py` | Recommend by title or Spotify ID |
| `ds-music-evaluate` | `evaluate.py` | Compute proxy metrics |
| `ds-music-reccomendation` | `__init__.py` | Package entry point |

Each script also works as `python -m ds_music_reccomendation.<module>`, which is
useful when a shell blocks generated executables.

### Streamlit

```bash
uv run --env-file .env python -m streamlit run src/ds_music_reccomendation/app.py
```

`app.run_app()` configures the page, logo and navigation, then delegates to the
selected page. Page files execute top to bottom as Streamlit scripts.

### Notebooks

The three notebooks are numbered in execution order:

1. exploration and data quality;
2. preprocessing and feature-matrix construction;
3. model inspection, proxy evaluation and clustering.

They import the package modules where possible so notebook results match the
CLI. They are documentation and exploration tools, not part of the runtime path.

## 7. Streamlit application

```text
app.py
├── Tune finder          (app.py main)
├── My taste             (app_pages/taste_profile.py)
├── Popularity           (app_pages/popularity_page.py)
└── Data and process     (app_pages/data_story.py)
```

Shared behavior:

- `ui_models.load_model()`, `load_search()` and `load_popularity_model()` use
  `st.cache_resource` so each process loads an artifact once;
- `ui_tracks.load_spotify_client()` returns `None` when credentials are absent,
  allowing the app to degrade gracefully;
- `ui_tracks.fetch_spotify_tracks()` caches API responses for one hour;
- missing artifacts or missing CSVs produce actionable error messages and a
  `st.stop()` rather than a traceback.

`app.py` also exports `parse_spotify_track_id()` and `album_artwork_url()` for
tests and reuse.

## 8. Design invariants

These rules should remain true when modifying the project:

1. **Track IDs are keys.** Do not collapse rows by title.
2. **Versions stay together for splitting.** Use `song_groups()` for any split
   or target-encoding boundary.
3. **Genres are evaluation metadata.** Do not add artist-level genres to the
   recommendation feature matrix without re-evaluating the model.
4. **No target leakage.** Artist/genre popularity features must be computed out
   of fold, and test rows must never influence training or model selection.
5. **Preprocessing is fitted once and reused.** The saved transformer must match
   the one used to index the catalogue.
6. **Missing audio features are imputed, not invented.** External-track
   recommendations should be labelled approximate.
7. **Artifacts are versioned and disposable.** A schema change requires a
   version bump and a retrain.
8. **Results are de-duplicated by song group.** A recommendation list should not
   contain multiple versions of the same recording.
9. **Report association, not causation.** Popularity charts and permutation
   importance describe patterns in this dataset, not causal effects.

## 9. Testing

The test suite is organized by module:

| Test file | Focus |
| --- | --- |
| `tests/test_app.py` | Track-ID parsing, app helpers |
| `tests/test_pages.py` | Page-level behavior and rendering helpers |
| `tests/test_recommender.py` | Fit, similarity, de-duplication, artifact round-trip |
| `tests/test_popularity.py` | Splits, target encoding, metrics, model selection, artifact |
| `tests/test_popularity_eda.py` | Histogram, box summaries, correlations |
| `tests/test_search.py` | Ranking tiers, normalization, de-duplication |
| `tests/test_sound_clusters.py` | Clustering, naming, profiles |
| `tests/test_spotify.py` | Client validation, token flow, API fallbacks |
| `tests/test_taste_profile.py` | Multi-song recommendations and exclusions |

Run the suite with:

```bash
uv run pytest
```

Tests use synthetic or minimal frames where possible, so they do not require a
trained artifact or Spotify credentials. The commands that do require real data
fail with explicit messages.

## 10. Extension guide

### Add a new recommendation feature

1. Add the column to the appropriate list in `features.py`.
2. Decide whether it is numeric or categorical; update `STORED_COLUMNS` if it
   must be available at prediction time.
3. Retrain (`ds-music-train`) and re-run evaluation and tests.
4. Update `docs/CONCEPTS.md` if the feature changes the model's interpretation.

### Change the distance metric

`MusicRecommender` accepts any metric supported by `NearestNeighbors`. Changing
it affects the meaning of `similarity = 1 - distance`, so update the UI copy and
re-evaluate. Cosine is the default because it is bounded and behaves well after
standardization.

### Add a popularity model

1. Add the estimator to `_build_regressor()` and `MODEL_NAMES`.
2. Keep the validation-based selection and test-set reporting intact.
3. If the model needs new inputs, add them in `_build_model()` and retrain.
4. Update the model comparison documentation and the results table copy.

### Add a feature set

Define the set near `FEATURE_SETS`, extend `feature_columns()`, and make sure
`_build_model()` and `_Candidate` can construct its inputs. Update the app's
step-by-step display if the number of sets changes.

### Change search ranking

The tier function in `search.py` is the place to change matching priority.
Preserve the final de-duplication by normalized title + artist and the popularity
tie-break, or the catalogue's many reissues will flood the results.

### Add a new page

Create a module under `app_pages/`, import shared loaders from `ui_models.py`,
and register it in `app.run_app()` with an icon, title and help text. Reuse
`ui_tracks.render_card_grid()` for recommendation output so cards stay
consistent.

### Change an artifact schema

Bump the module's `ARTIFACT_VERSION`, update `save()` and `load()` together, and
document the migration. Never silently load an artifact with an incompatible
shape.
