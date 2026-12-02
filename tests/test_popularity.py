import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ds_music_reccomendation.popularity import (
    AUDIO_ONLY, FULL, HIT_AWARE, MODEL_NAMES, WITH_YEAR, PopularityPredictor, song_groups, split_tracks,
)


def popularity_tracks(count: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    audio = [
        "acousticness", "danceability", "energy", "instrumentalness", "liveness",
        "loudness", "speechiness", "tempo", "valence",
    ]
    frame = pd.DataFrame(rng.random((count, len(audio))), columns=audio)
    frame["tempo"] = 60 + 100 * frame["tempo"]
    frame["id"] = [f"id-{i}" for i in range(count)]
    frame["name"] = [f"Song {i // 2}" for i in range(count)]
    frame["artists"] = [f"['Artist {i // 2}']" for i in range(count)]
    frame["year"] = rng.integers(1950, 2021, count)
    frame["duration_ms"] = rng.integers(100_000, 300_000, count)
    frame["explicit"] = rng.integers(0, 2, count)
    frame["key"] = rng.integers(0, 12, count)
    frame["mode"] = rng.integers(0, 2, count)
    frame["popularity"] = (80 * frame["energy"] + rng.normal(0, 3, count)).clip(0, 100)
    return frame


class SplitTests(unittest.TestCase):
    def test_split_covers_every_row_once_and_keeps_song_copies_together(self) -> None:
        tracks = popularity_tracks()
        parts = split_tracks(tracks)
        self.assertEqual(sorted(np.concatenate(parts).tolist()), list(range(len(tracks))))
        groups = song_groups(tracks).to_numpy()
        train, validation, test = (set(groups[part]) for part in parts)
        self.assertFalse(train & validation or train & test or validation & test)

    def test_groups_ignore_title_case_and_spacing(self) -> None:
        tracks = popularity_tracks(4)
        tracks["name"] = ["Hi", " hi ", "HI", "Bye"]
        tracks["artists"] = "['A']"
        self.assertEqual(song_groups(tracks).nunique(), 2)


class VersionTests(unittest.TestCase):
    def test_remasters_and_remixes_count_as_the_same_song(self) -> None:
        tracks = popularity_tracks(6)
        tracks["name"] = ["Hey Jude", "Hey Jude - Remastered 2015", "Hey Jude (Live)",
                          "hey jude [Mono]", "Hey You", "(Untitled)"]
        tracks["artists"] = ["['A']", "['A', 'B']", "['A']", "['A']", "['A']", "['A']"]
        groups = song_groups(tracks).tolist()
        self.assertEqual(len(set(groups[:4])), 1)
        self.assertEqual(len(set(groups)), 3)

    def test_different_artists_stay_separate(self) -> None:
        tracks = popularity_tracks(2).assign(name="Hello", artists=["['A']", "['B']"])
        self.assertEqual(song_groups(tracks).nunique(), 2)

    def test_split_never_separates_versions(self) -> None:
        tracks = popularity_tracks()
        tracks["artists"] = "['A']"
        tracks["name"] = [
            f"Song {i // 2}" + (" - Live" if i % 2 else "") for i in range(len(tracks))
        ]
        groups = song_groups(tracks).to_numpy()
        parts = [set(groups[part]) for part in split_tracks(tracks)]
        self.assertFalse(parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])


class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tracks = popularity_tracks()
        cls.model = PopularityPredictor(n_estimators=10).fit(cls.tracks)

    def test_reports_every_model_for_each_feature_set(self) -> None:
        rows = self.model.metrics_
        self.assertEqual(len(rows), 16)
        self.assertEqual(set(rows["model"]), {*MODEL_NAMES, HIT_AWARE})
        self.assertEqual(set(rows["features"]), {AUDIO_ONLY, WITH_YEAR, FULL})
        self.assertTrue(np.isfinite(rows[["MAE", "RMSE", "R²"]].to_numpy()).all())

    def test_reported_metrics_match_the_saved_model_on_unseen_songs(self) -> None:
        tracks = self.tracks.assign(genres=[[]] * len(self.tracks))
        test = tracks[tracks["id"].isin(self.model.test_ids_)]
        for features in (AUDIO_ONLY, WITH_YEAR, FULL):
            error = test["popularity"] - self.model.predict(test, features)
            rows = self.model.metrics_
            row = rows[
                (rows["features"] == features) & (rows["model"] == self.model.best_[features])
            ].iloc[0]
            self.assertAlmostEqual(row["MAE"], error.abs().mean())
            self.assertAlmostEqual(row["RMSE"], float(np.sqrt((error**2).mean())))

    def test_learns_a_real_relationship(self) -> None:
        rows = self.model.metrics_.set_index(["features", "model"])
        self.assertGreater(rows.loc[(AUDIO_ONLY, "Linear Regression"), "R²"], 0.8)
        self.assertEqual(
            self.model.importance_.query("features == @AUDIO_ONLY").iloc[0]["feature"], "energy"
        )

    def test_best_model_has_lowest_validation_error_and_is_not_baseline(self) -> None:
        self.assertEqual(self.model.best_[FULL], HIT_AWARE)
        for features in (AUDIO_ONLY, WITH_YEAR):
            name = self.model.best_[features]
            scores = self.model.validation_rmse_[features]
            candidates = {k: v for k, v in scores.items() if k != MODEL_NAMES[0]}
            self.assertEqual(name, min(candidates, key=candidates.get))

    def test_predictions_stay_between_0_and_100(self) -> None:
        extreme = self.tracks.head(2).assign(energy=[-50.0, 50.0])
        for features in (AUDIO_ONLY, WITH_YEAR, FULL):
            predictions = self.model.predict(extreme, features)
            self.assertTrue(((predictions >= 0) & (predictions <= 100)).all())

    def test_audio_only_prediction_ignores_year(self) -> None:
        rows = self.tracks.head(5)
        np.testing.assert_array_equal(
            self.model.predict(rows, AUDIO_ONLY),
            self.model.predict(rows.assign(year=1921), AUDIO_ONLY),
        )

    def test_with_year_model_learns_from_year(self) -> None:
        tracks = popularity_tracks()
        tracks["popularity"] = tracks["year"] - 1940
        model = PopularityPredictor(n_estimators=5).fit(tracks)
        rows = model.metrics_.set_index(["features", "model"])
        self.assertGreater(rows.loc[(WITH_YEAR, "Linear Regression"), "R²"], 0.99)
        self.assertLess(rows.loc[(AUDIO_ONLY, "Linear Regression"), "R²"], 0.3)

    def test_zero_tempo_is_treated_as_missing(self) -> None:
        rows = self.tracks.head(5)
        np.testing.assert_array_equal(
            self.model.predict(rows.assign(tempo=0), WITH_YEAR),
            self.model.predict(rows.assign(tempo=np.nan), WITH_YEAR),
        )

    def test_popularity_is_not_needed_to_predict(self) -> None:
        self.model.predict(self.tracks.drop(columns="popularity").head(1), WITH_YEAR)

    def test_save_and_load_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = self.model.save(Path(folder) / "model.pkl.gz")
            loaded = PopularityPredictor.load(path)
        np.testing.assert_array_equal(
            loaded.predict(self.tracks, WITH_YEAR), self.model.predict(self.tracks, WITH_YEAR)
        )
        self.assertEqual(loaded.test_ids_, self.model.test_ids_)

    def test_missing_artifact_explains_how_to_train(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "ds-music-train-popularity"):
            PopularityPredictor.load("does-not-exist.pkl.gz")

    def test_missing_columns_are_named(self) -> None:
        with self.assertRaisesRegex(ValueError, "energy"):
            PopularityPredictor().fit(self.tracks.drop(columns="energy"))
        with self.assertRaisesRegex(ValueError, "energy"):
            self.model.predict(self.tracks.drop(columns="energy"), AUDIO_ONLY)


def artist_tracks(count: int = 600) -> pd.DataFrame:
    """Songs whose popularity depends only on the artist."""

    tracks = popularity_tracks(count)
    tracks["name"] = [f"Title {i}" for i in range(count)]
    tracks["artists"] = [f"['Artist {i % 20}']" for i in range(count)]
    tracks["popularity"] = [5.0 * (i % 20) for i in range(count)]
    return tracks


class FullModelTests(unittest.TestCase):
    def test_learns_from_artists(self) -> None:
        model = PopularityPredictor(n_estimators=10).fit(artist_tracks())
        best = model.metrics_.groupby("features")["R²"].max()
        self.assertGreater(best[FULL], 0.8)
        self.assertLess(best[WITH_YEAR], 0.3)

    def test_learns_from_genres(self) -> None:
        tracks = artist_tracks()
        tracks["artists"] = [f"['Solo {i}']" for i in range(len(tracks))]
        genres = pd.DataFrame(
            {
                "artists": [f"Solo {i}" for i in range(len(tracks))],
                "genres": [f"['genre {i % 20}']" for i in range(len(tracks))],
            }
        )
        model = PopularityPredictor(n_estimators=10).fit(tracks, genres)
        self.assertGreater(model.metrics_.groupby("features")["R²"].max()[FULL], 0.8)

    def test_changing_test_answers_never_changes_predictions(self) -> None:
        tracks = artist_tracks()
        _, _, test = split_tracks(tracks)
        changed = tracks.copy()
        changed.loc[test, "popularity"] = 100 - changed.loc[test, "popularity"]
        first = PopularityPredictor(n_estimators=5).fit(tracks)
        second = PopularityPredictor(n_estimators=5).fit(changed)
        for features in (AUDIO_ONLY, WITH_YEAR, FULL):
            np.testing.assert_allclose(
                first.predict(tracks, features), second.predict(tracks, features)
            )

    def test_displayed_scores_cannot_memorise_the_answer(self) -> None:
        tracks = popularity_tracks()
        tracks["popularity"] = np.random.default_rng(0).integers(0, 101, len(tracks))
        # Copies share one answer, so any leak between copies would be obvious.
        tracks["popularity"] = tracks.groupby("name")["popularity"].transform("first")
        model = PopularityPredictor(n_estimators=10).fit(tracks)
        scores = model.catalogue_.loc[tracks["id"]]
        for features in (AUDIO_ONLY, WITH_YEAR, FULL):
            self.assertLess(abs(np.corrcoef(scores[features], tracks["popularity"])[0, 1]), 0.25)

    def test_one_song_artist_gains_nothing_from_its_own_answer(self) -> None:
        tracks = popularity_tracks()
        tracks["popularity"] = np.random.default_rng(0).integers(0, 101, len(tracks))
        tracks["name"] = [f"Title {i}" for i in range(len(tracks))]
        tracks["artists"] = [f"['Solo {i}']" for i in range(len(tracks))]
        model = PopularityPredictor(n_estimators=10).fit(tracks)
        self.assertLess(model.metrics_.query("features == @FULL")["R²"].max(), 0.2)

    def test_every_song_has_a_score_and_a_sensible_range(self) -> None:
        tracks = popularity_tracks()
        table = PopularityPredictor(n_estimators=10).fit(tracks).catalogue_
        self.assertEqual(sorted(table.index), sorted(tracks["id"]))
        self.assertFalse(table.isna().any().any())
        self.assertTrue((table["low"] <= table[FULL]).all())
        self.assertTrue((table[FULL] <= table["high"]).all())
        self.assertTrue((table["low"] >= 0).all() and (table["high"] <= 100).all())
        actual = tracks.set_index("id")["popularity"].loc[table.index]
        coverage = ((actual >= table["low"]) & (actual <= table["high"])).mean()
        self.assertGreater(coverage, 0.7)

    def test_unknown_artist_and_missing_details_still_work(self) -> None:
        model = PopularityPredictor(n_estimators=5).fit(artist_tracks())
        row = artist_tracks(1).drop(columns=["id", "name", "popularity"])
        row["artists"] = "['Nobody']"
        self.assertTrue(np.isfinite(model.predict(row, FULL)).all())

    def test_row_order_does_not_change_predictions(self) -> None:
        tracks = artist_tracks()
        model = PopularityPredictor(n_estimators=5).fit(tracks)
        shuffled = tracks.sample(frac=1, random_state=1)
        np.testing.assert_allclose(
            model.predict(shuffled, FULL), pd.Series(model.predict(tracks, FULL)).loc[shuffled.index]
        )

    def test_learns_from_an_artists_recent_songs(self) -> None:
        tracks = artist_tracks()
        early = tracks["year"] < 1985
        artist = np.arange(len(tracks)) % 20
        # Each artist swaps between loved and ignored halfway through the years.
        tracks["popularity"] = np.where(early == (artist % 2 == 0), 80.0, 10.0)
        model = PopularityPredictor(n_estimators=10).fit(tracks)
        rows = model.metrics_.set_index(["features", "model"])
        self.assertGreater(rows.loc[(FULL, HIT_AWARE), "R²"], 0.7)

    def test_hit_aware_model_gives_hits_more_weight(self) -> None:
        from ds_music_reccomendation.popularity import _hit_weights

        np.testing.assert_array_equal(
            _hit_weights(np.array([0, 59, 60, 74, 75, 100])), [1, 1, 2, 2, 6, 6]
        )
