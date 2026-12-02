"""Train, evaluate and use models that predict Spotify popularity (0-100)."""

from __future__ import annotations

import argparse
import gzip
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import PROJECT_ROOT, load_artist_genres, load_tracks
from .features import FEATURE_COLUMNS, build_preprocessor, parse_artist_list, prepare_tracks, primary_artist

POPULARITY_ARTIFACT = PROJECT_ROOT / "artifacts" / "popularity_model.pkl.gz"
ARTIFACT_VERSION = 3
AUDIO_ONLY = "Audio only"
WITH_YEAR = "Audio + year"
FULL = "Audio + year + artist + genre"
FEATURE_SETS = [AUDIO_ONLY, WITH_YEAR, FULL]
MODEL_NAMES = [
    "Average baseline",
    "Linear Regression",
    "Random Forest",
    "Gradient Boosting",
    "Extra Trees",
]
HIT_AWARE = "Hit-aware Blend"
TITLE_WORDS = ["remaster", "live", "feat", "remix", "version", "mono", "stereo", "edit", " - "]
TITLE_FEATURES = ["month", "day", "artist_count", "genre_count", "title_length"] + [
    f"title_{word.strip()}" for word in TITLE_WORDS
]


def feature_columns(features: str) -> list[str]:
    """Return the core model inputs for one of the three feature sets."""

    return FEATURE_COLUMNS + (["year"] if features != AUDIO_ONLY else [])


def _require_columns(tracks: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in tracks.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def song_groups(tracks: pd.DataFrame) -> pd.Series:
    """Identify versions of a song: copies, remasters, remixes and live takes.

    Bracketed text and anything after " - " is ignored, so "Song - Remastered"
    and "Song (Live)" belong with "Song" when the main artist is the same.
    """

    full = tracks["name"].astype(str).str.casefold().str.strip()
    base = full.str.replace(r"\s*[\(\[].*?[\)\]]", "", regex=True)
    base = base.str.replace(r"\s+-\s.*$", "", regex=True).str.strip()
    artist = tracks["artists"].map(primary_artist).str.casefold()
    return base.where(base != "", full) + "\x00" + artist


def split_tracks(tracks: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split rows about 64/16/20 into train, validation and test sets.

    Versions of the same song always land in the same set, so a model is never
    tested on a song it has already seen under a different ID or title.
    """

    groups = song_groups(tracks).to_numpy()
    rows = np.arange(len(tracks))
    rest, test = next(
        GroupShuffleSplit(1, test_size=0.2, random_state=42).split(rows, groups=groups)
    )
    train, validation = next(
        GroupShuffleSplit(1, test_size=0.2, random_state=42).split(rest, groups=groups[rest])
    )
    return rest[train], rest[validation], test


def _inputs(tracks: pd.DataFrame, features: str) -> pd.DataFrame:
    columns = feature_columns(features)
    _require_columns(tracks, columns)
    inputs = tracks[columns].copy()
    # A tempo of 0 BPM means Spotify could not detect one, so it is missing data.
    inputs["tempo"] = inputs["tempo"].astype(float).replace(0.0, np.nan)
    return inputs


def _details(tracks: pd.DataFrame) -> pd.DataFrame:
    """Build inputs from the release date, artists, genres and title."""

    def column(name: str, default: object) -> pd.Series:
        if name in tracks.columns:
            return tracks[name]
        return pd.Series([default] * len(tracks), index=tracks.index)

    released = column("release_date", "").astype(str)
    names = column("name", "").astype(str)
    details = {
        "month": pd.to_numeric(released.str[5:7], errors="coerce").astype(float),
        "day": pd.to_numeric(released.str[8:10], errors="coerce").astype(float),
        "artist_count": column("artists", None).map(lambda value: len(parse_artist_list(value))),
        "genre_count": column("genres", None).map(lambda value: len(parse_artist_list(value))),
        "title_length": names.str.len(),
    }
    for word in TITLE_WORDS:
        details[f"title_{word.strip()}"] = names.str.contains(
            word, case=False, regex=False
        ).astype(int)
    return pd.DataFrame(details, index=tracks.index)


def _release_days(tracks: pd.DataFrame) -> np.ndarray:
    """Days since 1921, using mid-year when only the release year is known."""

    estimate = (tracks["year"].to_numpy(dtype=float) - 1921) * 365.25 + 182
    if "release_date" not in tracks.columns:
        return estimate
    text = tracks["release_date"].astype(str)
    dates = pd.to_datetime(text.where(text.str.len() == 10), errors="coerce")
    days = ((dates - pd.Timestamp("1921-01-01")) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    return np.where(np.isnan(days), estimate, days)


def _release_keys(tracks: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return the main artist and the release date (or year) of each song."""

    artists = [(parse_artist_list(value) or ["unknown"])[0] for value in tracks["artists"]]
    dates = tracks["release_date" if "release_date" in tracks.columns else "year"]
    return artists, dates.astype(str).tolist()


class _RecentRecord:
    """Describe songs close in time: the artist's other songs, album and release date."""

    COLUMNS = ["recent_mean", "recent_weight", "nearest_max", "nearest_mean", "artist_max",
               "album_mean", "album_songs", "album_max", "date_mean"]

    def fit(self, tracks: pd.DataFrame, target: np.ndarray) -> "_RecentRecord":
        artists, dates = _release_keys(tracks)
        table = pd.DataFrame(
            {"artist": artists, "date": dates, "days": _release_days(tracks), "target": target}
        )
        self.by_artist_ = {
            artist: (rows["days"].to_numpy(), rows["target"].to_numpy())
            for artist, rows in table.groupby("artist")
        }
        albums = table.groupby(["artist", "date"])["target"].agg(["mean", "size", "max"])
        self.albums_ = {key: tuple(row) for key, row in zip(albums.index, albums.to_numpy())}
        self.dates_ = table.groupby("date")["target"].mean().to_dict()
        return self

    def transform(self, tracks: pd.DataFrame) -> pd.DataFrame:
        output = np.full((len(tracks), len(self.COLUMNS)), np.nan)
        days = _release_days(tracks)
        for row, (artist, date) in enumerate(zip(*_release_keys(tracks))):
            if artist in self.by_artist_:
                times, scores = self.by_artist_[artist]
                distance = np.abs(times - days[row])
                weights = np.exp(-distance / 500)
                total = weights.sum()
                if total > 1e-6:
                    output[row, 0:2] = (weights * scores).sum() / total, total
                nearest = scores[np.argsort(distance, kind="stable")[:8]]
                output[row, 2:5] = nearest.max(), nearest.mean(), scores.max()
            output[row, 5:8] = self.albums_.get((artist, date), (np.nan,) * 3)
            output[row, 8] = self.dates_.get(date, np.nan)
        return pd.DataFrame(output, columns=self.COLUMNS, index=tracks.index)


def _hit_weights(target: np.ndarray) -> np.ndarray:
    """Count popular songs more in training, because they are rare."""

    return 1.0 + 1.0 * (target >= 60) + 4.0 * (target >= 75)


class _HitAwareBlend(RegressorMixin, BaseEstimator):
    """Average of Extra Trees and Gradient Boosting, trained with hit weights.

    The weights were chosen on validation songs as the ones that most reduced the
    error on songs scoring 85 or more without raising the overall error.
    """

    def __init__(self, n_estimators: int) -> None:
        self.models = [
            ExtraTreesRegressor(
                n_estimators=n_estimators, min_samples_leaf=2, max_features=0.6,
                n_jobs=-1, random_state=42,
            ),
            HistGradientBoostingRegressor(
                max_iter=600, learning_rate=0.05, max_leaf_nodes=63, random_state=42
            ),
        ]

    def fit(self, inputs: np.ndarray, target: np.ndarray) -> "_HitAwareBlend":
        for model in self.models:
            model.fit(inputs, target, sample_weight=_hit_weights(target))
        return self

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        return np.mean([model.predict(inputs) for model in self.models], axis=0)

    def __sklearn_is_fitted__(self) -> bool:
        return True


class _TrackRecord:
    """Summarise how popular each artist and genre was, compared with their era.

    Only the rows given to ``fit`` are used, so it must never see rows whose
    popularity is being predicted.
    """

    SMOOTHING = 5  # Pulls artists and genres with few songs towards average.

    def fit(self, tracks: pd.DataFrame, target: np.ndarray) -> "_TrackRecord":
        by_year = pd.Series(target).groupby(tracks["year"].to_numpy()).mean()
        self.year_mean_ = by_year.rolling(3, center=True, min_periods=1).mean()
        self.mean_ = float(np.mean(target))
        self.recent_ = _RecentRecord().fit(tracks, target)
        residual = target - self._expected(tracks)
        self.tables_: dict[str, dict[str, tuple[float, int, float]]] = {}
        for column in ("artists", "genres"):
            entries = pd.DataFrame(
                {"key": self._lists(tracks, column), "residual": residual}
            ).explode("key").dropna()
            grouped = entries.groupby("key")["residual"].agg(["sum", "size", "max"])
            self.tables_[column] = {
                key: (total / (size + self.SMOOTHING), int(size), top)
                for key, total, size, top in grouped.itertuples()
            }
        return self

    def _expected(self, tracks: pd.DataFrame) -> np.ndarray:
        return tracks["year"].map(self.year_mean_).fillna(self.mean_).to_numpy(dtype=float)

    @staticmethod
    def _lists(tracks: pd.DataFrame, column: str) -> list[list[str]]:
        if column not in tracks.columns:
            return [[] for _ in range(len(tracks))]
        return [parse_artist_list(value) for value in tracks[column]]

    def transform(self, tracks: pd.DataFrame) -> pd.DataFrame:
        output = {"year_average": self._expected(tracks)}
        unknown = (0.0, 0, 0.0)
        for column in ("artists", "genres"):
            table = self.tables_[column]
            found = [
                [table.get(key, unknown) for key in keys] or [unknown]
                for keys in self._lists(tracks, column)
            ]
            output[f"{column}_mean"] = np.array(
                [sum(row[0] for row in rows) / len(rows) for rows in found]
            )
            output[f"{column}_best_mean"] = np.array([max(row[0] for row in rows) for rows in found])
            if column == "artists":
                output["artists_songs"] = np.array([max(row[1] for row in rows) for rows in found])
                output["artists_top"] = np.array([max(row[2] for row in rows) for rows in found])
        table = pd.DataFrame(output, index=tracks.index)
        table["release_days"] = _release_days(tracks)
        return table.join(self.recent_.transform(tracks))


def _training_record(tracks: pd.DataFrame, target: np.ndarray) -> pd.DataFrame:
    """Describe each training song's artist without using that song's own answer."""

    parts = []
    folds = GroupKFold(5).split(tracks, groups=song_groups(tracks).to_numpy())
    for other, held_out in folds:
        record = _TrackRecord().fit(tracks.iloc[other], target[other])
        parts.append(record.transform(tracks.iloc[held_out]))
    return pd.concat(parts).loc[tracks.index]


def _build_regressor(name: str, n_estimators: int):
    return {
        "Average baseline": lambda: DummyRegressor(),
        "Linear Regression": lambda: LinearRegression(),
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=n_estimators, min_samples_leaf=5, max_features=0.5,
            n_jobs=-1, random_state=42,
        ),
        "Gradient Boosting": lambda: HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=63, random_state=42
        ),
        "Extra Trees": lambda: ExtraTreesRegressor(
            n_estimators=n_estimators, min_samples_leaf=4, max_features=0.5,
            n_jobs=-1, random_state=42,
        ),
        HIT_AWARE: lambda: _HitAwareBlend(n_estimators),
    }[name]()


def _build_model(name: str, features: str, n_estimators: int) -> Pipeline:
    preprocessor = build_preprocessor()
    extra = [] if features == AUDIO_ONLY else ["year"]
    steps = [
        (label, step, [*columns, *extra] if label == "numeric" else columns)
        for label, step, columns in preprocessor.transformers
    ]
    if features == FULL:
        record = ["year_average", "artists_mean", "artists_best_mean", "artists_songs",
                  "artists_top", "genres_mean", "genres_best_mean",
                  "release_days", *_RecentRecord.COLUMNS]
        numeric = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
        )
        steps.append(("details", numeric, [*TITLE_FEATURES, *record]))
    preprocessor.set_params(transformers=steps)
    return Pipeline([("prepare", preprocessor), ("model", _build_regressor(name, n_estimators))])


class _Candidate:
    """One regression model together with everything needed to build its inputs."""

    def __init__(self, name: str, features: str, n_estimators: int) -> None:
        self.features = features
        self.pipeline = _build_model(name, features, n_estimators)
        self.record: _TrackRecord | None = None

    def fit(
        self, tracks: pd.DataFrame, target: np.ndarray, record: pd.DataFrame | None = None
    ) -> "_Candidate":
        inputs = _inputs(tracks, self.features)
        if self.features == FULL:
            if record is None:
                record = _training_record(tracks, target)
            self.record = _TrackRecord().fit(tracks, target)
            inputs = inputs.join(_details(tracks)).join(record)
        self.pipeline.fit(inputs, target)
        return self

    def predict(self, tracks: pd.DataFrame) -> np.ndarray:
        inputs = _inputs(tracks, self.features)
        if self.record is not None:
            inputs = inputs.join(_details(tracks)).join(self.record.transform(tracks))
        return np.clip(self.pipeline.predict(inputs), 0, 100)


def _scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R²": float(r2_score(actual, predicted)),
    }


class PopularityPredictor:
    """Compare regression models and keep the best one for each feature set.

    The best audio and year models are chosen on the validation set. The final
    model is the hit-aware blend, whose settings were also chosen on validation
    songs. Reported metrics come from the test set, which is not used in training.
    ``catalogue_`` holds a score for every song, each made by a model that was
    not trained on that song or on any version of it.
    """

    def __init__(self, n_estimators: int = 100) -> None:
        self.n_estimators = n_estimators
        self.models_: dict[str, _Candidate] = {}
        self.best_: dict[str, str] = {}
        self.validation_rmse_: dict[str, dict[str, float]] = {}
        self.metrics_ = pd.DataFrame()
        self.importance_ = pd.DataFrame()
        self.catalogue_ = pd.DataFrame()
        self.test_ids_: frozenset[str] = frozenset()
        self.range_coverage_ = 0.0
        self.range_edges_ = np.array([])
        self.range_low_ = np.array([])
        self.range_high_ = np.array([])

    def fit(
        self, tracks: pd.DataFrame, artist_genres: pd.DataFrame | None = None
    ) -> "PopularityPredictor":
        _require_columns(
            tracks, [*feature_columns(FULL), "id", "name", "artists", "popularity"]
        )
        tracks = prepare_tracks(tracks, artist_genres)
        train, validation, test = split_tracks(tracks)
        development = np.concatenate([train, validation])
        target = tracks["popularity"].to_numpy(dtype=float)
        train_record = _training_record(tracks.iloc[train], target[train])
        development_record = _training_record(tracks.iloc[development], target[development])
        rows: list[dict[str, object]] = []

        for features in FEATURE_SETS:
            validation_rmse: dict[str, float] = {}
            best_rmse = np.inf
            for name in [*MODEL_NAMES, *([HIT_AWARE] if features == FULL else [])]:
                candidate = _Candidate(name, features, self.n_estimators)
                candidate.fit(tracks.iloc[train], target[train], train_record)
                predicted = candidate.predict(tracks.iloc[validation])
                rmse = _scores(target[validation], predicted)["RMSE"]
                validation_rmse[name] = rmse

                final = _Candidate(name, features, self.n_estimators)
                final.fit(tracks.iloc[development], target[development], development_record)
                scores = _scores(target[test], final.predict(tracks.iloc[test]))
                rows.append({"features": features, "model": name, **scores})

                # The baseline is only a reference point, never the chosen model.
                # The hit-aware blend is always the final model when available.
                better = name != MODEL_NAMES[0] and rmse < best_rmse
                if better or name == HIT_AWARE:
                    best_rmse = rmse
                    self.best_[features] = name
                    self.models_[features] = final
            self.validation_rmse_[features] = validation_rmse

        self.metrics_ = pd.DataFrame(rows)
        self.test_ids_ = frozenset(tracks["id"].iloc[test].astype(str))
        self.importance_ = pd.concat(
            [
                self._importance(features, tracks.iloc[test[:5000]], target[test[:5000]])
                for features in FEATURE_SETS
            ],
            ignore_index=True,
        )
        self._score_catalogue(tracks, target, test)
        return self

    def _importance(
        self, features: str, sample: pd.DataFrame, target: np.ndarray
    ) -> pd.DataFrame:
        """Measure how much R² drops when one song characteristic is shuffled."""

        columns = feature_columns(features)
        if features == FULL:
            columns = [*columns, "artists", "genres", "name", "release_date"]
        model = self.models_[features]
        original = r2_score(target, model.predict(sample))
        rng = np.random.default_rng(42)
        drops = {}
        for column in columns:
            if column not in sample.columns:
                continue
            shuffled = sample.copy()
            losses = []
            for _ in range(3):
                order = rng.permutation(len(sample))
                shuffled[column] = sample[column].iloc[order].set_axis(sample.index)
                losses.append(original - r2_score(target, model.predict(shuffled)))
            drops[column] = float(np.mean(losses))
        table = pd.DataFrame({"feature": list(drops), "importance": list(drops.values())})
        table.insert(0, "features", features)
        return table.sort_values("importance", ascending=False)

    def _score_catalogue(
        self, tracks: pd.DataFrame, target: np.ndarray, test: np.ndarray
    ) -> None:
        scores = {features: np.empty(len(tracks)) for features in FEATURE_SETS}
        folds = GroupKFold(5).split(tracks, groups=song_groups(tracks).to_numpy())
        for other, held_out in folds:
            for features in FEATURE_SETS:
                candidate = _Candidate(self.best_[features], features, self.n_estimators)
                candidate.fit(tracks.iloc[other], target[other])
                scores[features][held_out] = candidate.predict(tracks.iloc[held_out])

        # Learn the typical error around each score from non-test songs only,
        # so the test songs can confirm how often the range is right.
        is_test = np.zeros(len(tracks), dtype=bool)
        is_test[test] = True
        predicted = scores[FULL]
        error = target - predicted
        self.range_edges_ = np.unique(
            np.quantile(predicted[~is_test], np.linspace(0, 1, 21)[1:-1])
        )
        bins = np.searchsorted(self.range_edges_, predicted)
        low, high = [], []
        for index in range(len(self.range_edges_) + 1):
            errors = error[~is_test & (bins == index)]
            errors = errors if len(errors) else error[~is_test]
            low.append(np.quantile(errors, 0.1))
            high.append(np.quantile(errors, 0.9))
        self.range_low_, self.range_high_ = np.array(low), np.array(high)
        lower, upper = self.likely_range(predicted)
        inside = (target >= np.floor(lower)) & (target <= np.ceil(upper))
        self.range_coverage_ = float(inside[is_test].mean())
        self.catalogue_ = pd.DataFrame(
            {**scores, "low": lower, "high": upper}, index=tracks["id"].astype(str).to_numpy()
        )

    def likely_range(self, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the range expected to contain about 80% of real scores."""

        predicted = np.asarray(predicted, dtype=float)
        bins = np.searchsorted(self.range_edges_, predicted)
        low = np.minimum(predicted + self.range_low_[bins], predicted)
        high = np.maximum(predicted + self.range_high_[bins], predicted)
        return np.clip(low, 0, 100), np.clip(high, 0, 100)

    def predict(self, tracks: pd.DataFrame, features: str = FULL) -> np.ndarray:
        """Predict popularity, limited to Spotify's 0-100 range."""

        if features not in self.models_:
            raise RuntimeError("Model is not fitted for this feature set.")
        return self.models_[features].predict(tracks)

    def save(self, path: str | Path = POPULARITY_ARTIFACT) -> Path:
        if not self.models_:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": ARTIFACT_VERSION, "state": self.__dict__}
        with gzip.open(destination, "wb", compresslevel=5) as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return destination

    @classmethod
    def load(cls, path: str | Path = POPULARITY_ARTIFACT) -> "PopularityPredictor":
        source = Path(path).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(
                f"Model artifact {source} does not exist. "
                "Run `ds-music-train-popularity` first."
            )
        with gzip.open(source, "rb") as handle:
            payload = pickle.load(handle)
        if payload.get("version") != ARTIFACT_VERSION:
            raise ValueError("Unsupported popularity model version; retrain the model.")
        predictor = cls()
        predictor.__dict__.update(payload["state"])
        return predictor


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory containing the Spotify CSV files.")
    parser.add_argument("--output", type=Path, default=POPULARITY_ARTIFACT)
    args = parser.parse_args(argv)
    predictor = PopularityPredictor().fit(
        load_tracks(args.data_dir), load_artist_genres(args.data_dir)
    )
    destination = predictor.save(args.output)
    print(predictor.metrics_.round(3).to_string(index=False))
    for features, name in predictor.best_.items():
        if features == FULL:
            print(f"Model for {features}: {name} (always used; its settings were chosen on validation data)")
        else:
            print(f"Best model for {features}: {name} (chosen on validation data)")
    print(f"Likely range contains {predictor.range_coverage_:.1%} of unseen songs")
    print(f"Model saved to {destination}")


if __name__ == "__main__":
    # Run the imported module so saved classes are not pickled as "__main__".
    from ds_music_reccomendation.popularity import main as run

    run()
