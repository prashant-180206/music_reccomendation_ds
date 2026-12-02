# Concepts and methodology

This guide explains the main data-science and machine-learning ideas used in
Tune finder. It is written for someone who can read a little Python but may be
new to recommender systems. Code references point to the files that implement
each idea.

- [1. What kind of recommender is this?](#1-what-kind-of-recommender-is-this)
- [2. The data model](#2-the-data-model)
- [3. Feature engineering](#3-feature-engineering)
- [4. Preprocessing](#4-preprocessing)
- [5. How recommendations are made](#5-how-recommendations-are-made)
- [6. Evaluating a recommender without user ratings](#6-evaluating-a-recommender-without-user-ratings)
- [7. Popularity prediction](#7-popularity-prediction)
- [8. Sound groups and projections](#8-sound-groups-and-projections)
- [9. Search and Spotify fallback](#9-search-and-spotify-fallback)
- [10. Reproducibility and artifacts](#10-reproducibility-and-artifacts)
- [11. Glossary](#11-glossary)

## 1. What kind of recommender is this?

Most familiar recommenders are **collaborative filtering** systems. They use a
matrix of users and items, learn from ratings, plays, skips or purchases, and
find patterns such as "people who liked these songs also liked that one".

This project has **no user-item interactions**. The dataset describes songs, not
listeners. That rules out collaborative filtering. Instead Tune finder uses
**content-based recommendation**:

> If two tracks have similar measurable audio characteristics, a listener who
> likes one is likely to enjoy the other.

The system represents every song as a point in a feature space and retrieves the
nearest points. It does not learn individual user preferences, so the main page
is best understood as **"more songs that sound like this one"** rather than a
personalized feed. The **My taste** page adds a small amount of personalization
by averaging the features of songs the user explicitly chooses.

The project also contains a separate **popularity predictor**. That is a
supervised regression problem ("predict Spotify's 0–100 score") and is not used
to rank recommendations. Keeping the two models separate avoids optimizing
recommendations for popularity, which would make the catalogue less diverse.

**Code:** `recommender.py`, `popularity.py`, `app_pages/taste_profile.py`.

## 2. The data model

Five CSV files are used:

| File | One row per | Purpose |
| --- | --- | --- |
| `data.csv` | Spotify track | Main catalogue and audio features |
| `data_w_genres.csv` | artist | Genre tags joined onto tracks |
| `data_by_artist.csv` | artist | Pre-computed artist averages for EDA |
| `data_by_genres.csv` | genre | Pre-computed genre averages for EDA |
| `data_by_year.csv` | release year | Pre-computed yearly averages for EDA |

### Track identity

A Spotify track **ID** is the primary key. Titles are not unique: the same song
can appear as an album version, a remaster, a live recording, a radio edit and
several reissues. Using titles as keys would either merge genuinely different
recordings or drop them as duplicates.

The project therefore:

- de-duplicates exact repeated **IDs** only (`features.py`);
- keeps different recordings that share a title;
- groups versions for display and evaluation with `song_groups()`
  (`popularity.py`), which ignores bracketed text and anything after `" - "`
  and matches on the main artist.

For example, `"Song - Remastered"` and `"Song (Live)"` by the same main artist
belong to one song group. This prevents a recommendation list from being filled
with five versions of the same track and prevents the popularity model from
testing on a song it has already seen in another form.

### Genres are weak labels

Genre information comes from `data_w_genres.csv`, which is **artist-level**, not
track-level. Every track by an artist inherits that artist's genre list, and
roughly a tenth of tracks have no usable genre tags. Genres are therefore:

- **excluded** from the recommendation distance (they would add noise);
- used only for **evaluation** and display;
- treated as a noisy proxy, not ground truth.

**Code:** `data.py`, `features.py` (`prepare_tracks`, `artist_genre_lookup`),
`popularity.py` (`song_groups`).

## 3. Feature engineering

Feature engineering turns a raw row into the numbers a model can compare. The
recommender uses three groups of columns.

### Audio characteristics

These describe how a track sounds. Most are Spotify confidence scores between
0 and 1.

| Feature | Meaning (roughly) |
| --- | --- |
| `acousticness` | Confidence that the track is acoustic |
| `danceability` | How suitable the track is for dancing |
| `energy` | Perceived intensity and activity |
| `instrumentalness` | Likelihood that the track has no vocals |
| `liveness` | Likelihood that an audience is present |
| `loudness` | Overall loudness in decibels (usually negative) |
| `speechiness` | How much of the track is spoken word |
| `tempo` | Estimated beats per minute |
| `valence` | Musical positivity (happy vs. sad) |

A `tempo` of exactly 0 means Spotify could not detect a tempo, so the popularity
model treats it as missing data.

### Track context

`duration_ms` (track length) and `explicit` (0/1 flag) describe the recording
without describing its sound. They are included because they affect what a
listener considers a plausible substitute.

### Musical labels

`key` (0–11, a pitch class) and `mode` (0 = minor, 1 = major) are **nominal**
labels. The numbers identify categories; they are not quantities, so `key = 11`
is not "more key" than `key = 2`. They must be one-hot encoded.

### Derived columns

`prepare_tracks()` adds human-readable columns used for filtering, display and
grouping:

- `primary_artist` — first credited artist;
- `decade` — e.g. `"1990s"`;
- `duration_min` — duration in minutes;
- `genres` — inherited artist genres;
- `primary_genre` — first genre or `"unknown"`.

Only the model features are passed to the distance calculation. Identity and
metadata such as title, artist, year, popularity and genre are retained for
display and evaluation but deliberately left out of the recommender's feature
matrix.

**Code:** `features.py` (`AUDIO_FEATURES`, `CONTEXT_FEATURES`,
`CATEGORICAL_FEATURES`, `FEATURE_COLUMNS`, `prepare_tracks`).

## 4. Preprocessing

### Cleaning and joins

The raw files contain stringified Python lists such as `"['artist one',
'artist two']"`. `parse_artist_list()` safely parses these with
`ast.literal_eval` and falls back to plain text. The primary artist is extracted
so the track table can be joined to the artist-level genre table.

The same artist name can appear with different quoting or whitespace in the two
files, so `_clean_name()` strips wrapping quotes before joining.

### Missing values

Missing numeric values are replaced with the **median** of the column. The
median is robust to outliers, which matters for features such as `tempo` and
`loudness`. Missing key/mode values are replaced with the **most frequent**
category.

`SimpleImputer` is part of the scikit-learn pipeline, so the same imputation
statistics are reused at prediction time. This is especially important for the
Spotify fallback: audio features are unknown for an external track, so the
imputer fills them with catalogue medians (see section 9).

### Standardization

The numeric features use very different units: `tempo` is in BPM, `loudness` in
decibels, `duration_ms` in milliseconds and most other features are 0–1. A
distance calculation would otherwise be dominated by whichever feature has the
largest numbers. `StandardScaler` converts each feature to a **z-score**:

```text
z = (x - mean) / standard_deviation
```

After scaling, a difference of one unit means "one standard deviation" for every
feature, so each contributes on a comparable footing.

### One-hot encoding

`OneHotEncoder` turns each category into a binary column. For `mode` it produces
one column for major and one for minor; for `key` it produces one column per
pitch class. `handle_unknown="ignore"` means an unseen category at prediction
time becomes all zeros instead of raising an error.

The full recommender matrix therefore contains standardized numeric audio and
context features plus one-hot key/mode columns. For this dataset that is 25
dimensions.

### Fitting on the right data

For the **popularity** models, the preprocessing pipeline is fitted only on the
training rows. Fitting an imputer or scaler on validation/test data would leak
information about the evaluation set.

The **recommender** is unsupervised: it has no target to leak, so its scaler and
one-hot encoder are fitted on the catalogue it indexes. The fitted transformer is
saved in the artifact so query-time vectors are transformed exactly the same way.

**Code:** `features.py` (`build_preprocessor`, `feature_matrix`),
`popularity.py` (`_build_model`).

## 5. How recommendations are made

### Vector-space representation

After preprocessing, each song is a vector in a 25-dimensional space. Songs that
sound alike should have nearby vectors. This is the **vector-space model** of
content-based retrieval.

### Cosine similarity

The recommender uses **cosine distance**, implemented by
scikit-learn's `NearestNeighbors`:

```text
cosine_similarity(a, b) = (a · b) / (||a|| * ||b||)
cosine_distance(a, b)  = 1 - cosine_similarity(a, b)
```

Cosine compares the **direction** of two vectors rather than their length. A
similarity of 1 means the same direction, 0 means unrelated, and -1 means
opposite. The app displays `1 - distance` as a percentage.

A cosine score is a relative measure of closeness in this feature space. It is
**not** an accuracy score and should not be read as "the model is 92% confident
you will like this song".

### K-nearest neighbours (KNN)

KNN is a simple, non-parametric method: to find songs similar to a query, look at
the `k` closest points in the catalogue. There is no training objective to
minimize; "training" means storing the feature matrix and building an index.

The model uses `algorithm="brute"`, which compares the query against every
catalogue vector exactly. That is appropriate here: approximate indexes such as
trees can miss neighbours in high-dimensional spaces, and the catalogue is small
enough for exact search. The constructor's default `n_neighbors=21` covers the
evaluation's largest request (`k + 1`, where the extra neighbour is the query
itself); recommendation lists can ask for more candidates when they need to skip
duplicate versions.

### One seed song

`recommend_by_index()` transforms the seed, asks for its nearest neighbours and
removes the seed's own song group. The remaining tracks are ranked by distance.

### Several seed songs (the "taste profile")

`recommend_by_indices()` transforms every liked song and takes the **mean
vector**. This centroid is a simple user profile in audio-feature space: it
represents the average sound of the chosen songs. The catalogue is then ranked
by cosine similarity to that centroid. All liked songs and their other versions
are excluded from the results.

This is not collaborative filtering and it does not learn from listening
history. It is a transparent content-based profile built from explicit choices.

### De-duplication and version filtering

Candidate neighbours are scanned from closest to farthest. Before a track is
added to the result, its `song_groups()` key is checked. The first version of a
song is kept and later versions are skipped. The scan also skips any group the
user already liked. This is why the output never contains multiple copies of the
same recording.

### Out-of-catalogue tracks

If the seed is not in the local catalogue, the app fetches its metadata from
Spotify and calls `recommend_from_spotify_track()`. Only `duration_ms` and
`explicit` are known; the other audio features are missing and are imputed by
the saved preprocessor. The result is therefore **approximate** and the UI says
so explicitly.

**Code:** `recommender.py`, `features.py`, `app.py`, `app_pages/taste_profile.py`.

## 6. Evaluating a recommender without user ratings

A recommender is normally evaluated with held-out interactions: did the user
listen to, like or skip the recommended item? This dataset has no interactions,
so there is no direct ground truth. The project uses **proxy metrics** based on
independent metadata.

For a sample of tracks that have genre tags, the evaluation:

1. retrieves the `k` nearest neighbours, excluding the query itself;
2. checks whether each neighbour shares at least one genre tag with the query;
3. repeats the same check for random catalogue tracks as a baseline.

| Metric | Definition | What it tells you |
| --- | --- | --- |
| `genre_overlap_at_k` | Share of recommended neighbours sharing a genre with the seed | Whether recommendations are genre-consistent |
| `random_genre_overlap_at_k` | Same share for random tracks | The chance level for this catalogue |
| `lift_over_random` | `genre_overlap_at_k / random_genre_overlap_at_k` | How much better than chance |
| `same_primary_artist_at_k` | Share of neighbours by the same primary artist | Whether the model collapses onto one artist |
| `mean_cosine_similarity` | Mean `1 - distance` of retrieved neighbours | How close the retrieved songs are |
| `genre_tag_coverage` | Share of tracks with at least one genre tag | How much of the catalogue can be evaluated |

### Reading the numbers

A typical run with `k=10` and 500 sampled tracks reports roughly 28% genre
overlap versus about 7% for random tracks, or about 3.8× lift. The exact values
depend on the sample and the model artifact; run `ds-music-evaluate` for current
numbers.

Interpretation:

- **Lift** is more informative than raw overlap. Genre tags are artist-level and
  incomplete, so absolute overlap will never be near 100%.
- **High same-artist rate** can be good (the model finds an artist's other work)
  or bad (it lacks diversity). Artist is not an input, so this is a genuine
  emergent property.
- **Mean cosine similarity** describes the geometry of the result, not listener
  satisfaction.
- **Coverage** warns that a meaningful fraction of the catalogue has no labels.

These metrics cannot prove that a real user will enjoy the recommendations.
They only show that the model retrieves tracks that independent metadata
considers related. A production system would add online A/B tests, listening
history and explicit feedback.

**Code:** `evaluate.py` (`evaluate_model`).

## 7. Popularity prediction

The popularity model answers a different question: **given what is known about a
song, how popular is it likely to be on Spotify?** Spotify's `popularity` field
is a 0–100 score driven mostly by recent plays, so it is not a timeless measure
of quality.

### Why it is hard

Most songs score near 0, a small number are hits, and the dataset does not
contain marketing budgets, playlist placements, radio play, artist fame or
current cultural trends. The model can learn associations, but it cannot explain
causality, and it will systematically underestimate rare massive hits.

### Train / validation / test splits

The data is split roughly 64% train, 16% validation and 20% test
(`split_tracks`). Splits are **grouped by song group**, not by row. A remaster or
live version of a song therefore never appears in a different split from the
original. This prevents a subtle but serious form of leakage: otherwise the model
could memorize a song's popularity from one version and "predict" it for another.

- **Training** rows fit the models.
- **Validation** rows choose the best model for each feature set and tune the
  hit-aware blend.
- **Test** rows are untouched during development and produce the reported
  metrics.

### Three feature sets

The app compares models that receive progressively more information:

| Feature set | Inputs |
| --- | --- |
| Audio only | Audio features, key, mode, duration and explicit flag |
| Audio + year | The above plus release year |
| Audio + year + artist + genre | The above plus release details, artist/genre history and title clues |

The artist/genre features are **target-encoded** summaries. For example, an
artist's average popularity is replaced by the average **residual** after
subtracting the expected popularity for that release year. This answers "did
this artist's other songs do better or worse than similar-era songs?" rather than
simply "was the artist active in a popular era?" A smoothing constant pulls
artists with very few songs towards the overall average.

The "recent" features go further:

- a time-weighted average of the artist's other songs, with a decay of about 500
  days;
- the maximum and mean of the artist's eight nearest-in-time songs;
- album-level and release-date averages;
- title flags such as "live", "remaster", "remix" and "edit";
- days since 1921, so the model can represent release timing smoothly.

### Out-of-fold target encoding

Using a song's own popularity to build its artist/genre feature would leak the
answer into the input. `_training_record()` avoids this with `GroupKFold`:

1. split the training data into five groups of songs;
2. for each fold, fit the artist/genre summaries on the other four folds;
3. transform only the held-out fold.

Every training row therefore gets artist/genre features computed without its own
target. For catalogue scoring, the same idea is repeated across folds so each
song's score comes from a model that did not train on that song or any version of
it.

### Candidate models

| Model | Why it is included |
| --- | --- |
| Average baseline (`DummyRegressor`) | Establishes the score of always predicting the mean |
| Linear Regression | Simple, interpretable linear benchmark |
| Random Forest | Non-linear bagged trees, robust to outliers |
| Gradient Boosting (`HistGradientBoostingRegressor`) | Sequential trees that correct previous errors |
| Extra Trees | Randomized trees, often strong on tabular data |
| Hit-aware blend | Average of Extra Trees and Gradient Boosting, trained with hit weights |

The baseline is only a reference. For the audio-only and audio+year sets, the
best non-baseline model on validation data is kept. For the full feature set the
hit-aware blend is always used.

### The hit-aware blend

Hits are rare, so a model trained on raw rows tends to ignore them and predict
towards the average. `_HitAwareBlend` gives each training song a weight:

```text
weight = 1 + 1 * (popularity >= 60) + 4 * (popularity >= 75)
```

Songs below 60 get weight 1, songs from 60–74 get weight 2 and songs at 75+ get
weight 6. The blend then averages the predictions of Extra Trees and Gradient
Boosting. The weights were chosen on validation songs to reduce error on hits
without increasing overall error.

This is a deliberate trade-off: the model becomes more useful for the small
number of songs that matter most commercially, at the cost of being less
average-oriented elsewhere.

### Metrics

| Metric | Formula / meaning |
| --- | --- |
| MAE | Mean absolute error: average number of popularity points off |
| RMSE | Root mean squared error: like MAE but penalizes large mistakes more |
| R² | Fraction of variance explained; 1 is perfect, 0 is no better than predicting the mean, negative is worse |

Lower MAE/RMSE is better. Higher R² is better. R² is reported on unseen test
songs, so it is an honest measure of generalization for this dataset.

### The likely range

A point prediction hides uncertainty. The model estimates an **80% likely
range** by looking at its errors on songs not used to learn the range:

1. sort predictions into bins;
2. for each bin, take the 10th and 90th percentiles of the actual minus
   predicted errors;
3. add those offsets to a new prediction.

The range is clipped to 0–100. On the test set, the UI reports how often the real
score landed inside the range. Coverage is lower for huge hits because they are
rare and consistently underestimated.

### Permutation importance

To show which inputs matter, the model shuffles one column at a time and
measures how much R² drops. A large drop means the model relied on that column.
This is a measure of **association**, not causation: a shuffled column can break
correlations with other useful columns as well.

**Code:** `popularity.py` (`PopularityPredictor`, `_TrackRecord`,
`_RecentRecord`, `_HitAwareBlend`, `split_tracks`, `_scores`),
`app_pages/popularity_page.py`.

## 8. Sound groups and projections

The "Data and process" page uses unsupervised learning to describe the
catalogue. These groups are exploratory; they are not used by the recommender.

### K-means clustering

K-means partitions songs into `k` groups by minimizing the total squared distance
from each song to its group's centre (centroid). The project uses:

- the nine audio features only;
- median imputation for missing tempo;
- `StandardScaler`, because K-means uses Euclidean distance and is
  scale-sensitive;
- six clusters, `n_init=10` and a fixed random seed.

`k=6` is a presentation choice, not a discovered "correct" number. The groups
overlap substantially. The **silhouette score** measures how much closer a song
is to its own cluster than to the nearest other cluster; values near 1 are
well-separated, 0 means overlapping and negative values suggest misassignment.
A score around 0.2 means the groups are real but fuzzy, so the UI calls them
rough groups rather than distinct genres.

### Naming groups

Each cluster centre is expressed in standardized units. The feature with the
largest absolute value is the group's most distinctive trait; the sign says
whether it is high or low. A lookup table turns combinations such as
`("energy", +1)` into names like "Loud and energetic". Groups are named in order
of how distinctive their centres are so that strong traits get the good names
first.

### PCA

**Principal Component Analysis** finds orthogonal directions that maximize
variance in the data. Projecting onto the first two components gives a 2D map
that preserves the largest sources of variation. The song map uses PCA because
it is fast, deterministic and easy to compute for a large sample. The axes are
linear combinations of features and have no single natural meaning; only relative
positions matter.

### t-SNE

**t-distributed Stochastic Neighbour Embedding** is a non-linear method that
tries to keep nearby points nearby in the low-dimensional map. It is good at
revealing local clusters but does not preserve global distances, and the axes
have no meaning. The genre map uses t-SNE on genre-average songs (with PCA
initialization and a fixed seed) so that similar genres appear close together.

Because both methods are for visualization, distances on the maps should not be
used as model scores.

**Code:** `sound_clusters.py`, `app_pages/data_story.py`.

## 9. Search and Spotify fallback

### Ranked catalogue search

Simple substring search is not enough for song titles: users type accents
incorrectly, omit punctuation and may search for an artist instead of a title.
`SongSearch` builds a normalized index once and grades each candidate match:

| Tier | Meaning |
| ---: | --- |
| 0 | Exact title or base title |
| 1 | Base title plus an artist word |
| 2 | Exact artist |
| 3 | Title starts with the query |
| 4 | Query appears as a whole word sequence in the title |
| 5 | Title starts with the query, or all words appear somewhere |
| 6 | All but the last word match |
| 7 | Loose/partial matches |

Results are sorted by tier, then by whether the row is a non-remaster version,
then by popularity. Duplicate normalized titles by the same artist are removed.
This last step matters because the catalogue contains many reissues.

Normalization removes accents (Unicode NFKD), case, apostrophes and punctuation.
That lets `"Beyonce"` find `"Beyoncé"` and avoids false differences caused by
formatting.

### Cold start with the Spotify Web API

When a search has no local match, the app can query Spotify's Web API using the
**client-credentials flow**. The client:

1. exchanges `SPOTIFY_CLIENT_ID` + `SPOTIFY_CLIENT_SECRET` for an access token;
2. caches the token until shortly before it expires;
3. looks up a track by ID or searches by title/artist;
4. optionally fetches album artwork for result cards.

Spotify's currently supported API does **not** expose audio features, and the
recommendations endpoint is not available to new apps. The fallback therefore
has only track metadata. It uses the known duration and explicit flag and lets
the saved imputer fill in the missing audio features with catalogue medians.
Those matches are necessarily less precise than recommendations for songs already
in the local dataset. This is the classic **cold-start** problem: a new item has
no feature history.

The Spotify client is optional. Local search, recommendations and evaluation all
work without credentials; only album covers and out-of-catalogue lookups need
them. The client also handles apps that are blocked from the bulk `/tracks`
endpoint by falling back to parallel single-track requests.

**Code:** `search.py`, `spotify.py`, `ui_tracks.py`, `app.py`,
`recommender.py` (`recommend_from_spotify_track`).

## 10. Reproducibility and artifacts

### Fixed seeds

Random operations use explicit seeds (`random_state=42` in model training,
splitting, clustering, sampling and projections). This makes repeated runs
comparable. Some operations, such as the random-track picker in the app, are
intentionally random and are stored in Streamlit session state so the choice
does not jump on every rerun.

### Grouped splits

Both the popularity model and its feature summaries use grouped splits. The
group key is the song group, not the row or the track ID. This is the single most
important leakage guard in the project.

### Artifacts

Trained objects are serialized with `pickle` inside a gzip file:

- `artifacts/music_recommender.pkl.gz` — catalogue table, fitted preprocessor,
  KNN index, feature columns and configuration;
- `artifacts/popularity_model.pkl.gz` — fitted candidate models, metrics,
  feature importances, catalogue scores and calibration ranges.

Each artifact stores a **version number**. If the code's expected version does
not match, loading fails with a message to retrain. This prevents silently using
an artifact whose schema has changed.

The model classes are pickled as importable classes from
`ds_music_reccomendation`, not as `__main__`, so artifacts can be loaded from the
CLI and Streamlit app. The Streamlit helpers use `st.cache_resource` for model
objects and `st.cache_data` for expensive data/artwork fetches, so a page rerun
does not reload or retrain everything.

### Optional checkpoints

`notebooks/02_data_preprocessing.ipynb` can write `artifacts/tracks_prepared.csv`
and `artifacts/features.npy` for inspection. The CLI training path rebuilds the
prepared table from the raw CSVs, so a stale notebook checkpoint cannot
accidentally affect a trained model.

**Code:** `recommender.py` (`save`/`load`), `popularity.py` (`save`/`load`),
`ui_models.py`, `ui_tracks.py`.

## 11. Glossary

| Term | Meaning in this project |
| --- | --- |
| **Content-based filtering** | Recommending items by their own attributes, not by other users' behaviour |
| **Collaborative filtering** | Recommending from patterns in user-item interactions; not possible here |
| **Feature** | A numeric or categorical input describing a track |
| **Feature matrix** | The table of transformed feature vectors used by a model |
| **Vector-space model** | Representing items as points/vectors so closeness can be measured |
| **Cosine similarity** | Angle-based similarity between two vectors, from -1 to 1 |
| **Cosine distance** | `1 - cosine similarity`; used by KNN |
| **KNN** | K-nearest neighbours; retrieve the `k` closest points |
| **Centroid** | The mean of several vectors; used as a multi-song taste profile |
| **Standardization / z-score** | Rescaling a feature to mean 0 and standard deviation 1 |
| **Imputation** | Filling missing values, here with the median or most frequent category |
| **One-hot encoding** | Turning a categorical value into binary columns |
| **Proxy metric** | An indirect evaluation measure used when true ground truth is unavailable |
| **Lift** | Performance relative to a random baseline |
| **Regression** | Predicting a continuous value; here, popularity from 0 to 100 |
| **MAE / RMSE / R²** | Regression error and fit metrics |
| **Grouped split** | Keeping related rows (versions of a song) in the same data split |
| **Target encoding** | Replacing a category with a summary of its target values |
| **Out-of-fold encoding** | Computing target encodings from other folds to avoid leakage |
| **Permutation importance** | Measuring a feature's effect by shuffling it |
| **K-means** | Partitioning points into `k` groups around centroids |
| **Silhouette score** | How well-separated clusters are, from -1 to 1 |
| **PCA** | Linear projection onto directions of maximum variance |
| **t-SNE** | Non-linear projection that preserves local neighbourhoods |
| **Cold start** | Making recommendations for an item with little or no feature data |
| **Artifact** | A saved trained model and its supporting state |

## Further reading

- scikit-learn user guide: [Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html), [Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html), [Ensembles](https://scikit-learn.org/stable/modules/ensemble.html), [Clustering](https://scikit-learn.org/stable/modules/clustering.html), [Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Spotify Web API documentation: <https://developer.spotify.com/documentation/web-api>
- For the code-level view, see [ARCHITECTURE.md](ARCHITECTURE.md).
