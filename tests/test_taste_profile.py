import unittest

import numpy as np
import pandas as pd

from ds_music_reccomendation.recommender import MusicRecommender


def varied_tracks(count: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    audio = [
        "acousticness", "danceability", "energy", "instrumentalness", "liveness",
        "loudness", "speechiness", "tempo", "valence",
    ]
    frame = pd.DataFrame(rng.random((count, len(audio))), columns=audio)
    frame["id"] = [f"id-{i}" for i in range(count)]
    frame["name"] = [f"Song {i}" for i in range(count)]
    frame["artists"] = [f"['Artist {i}']" for i in range(count)]
    frame["year"] = 2000
    frame["popularity"] = np.arange(count)
    frame["duration_ms"] = rng.integers(100_000, 300_000, count)
    frame["explicit"] = 0
    frame["key"] = rng.integers(0, 12, count)
    frame["mode"] = rng.integers(0, 2, count)
    return frame


class TasteProfileTests(unittest.TestCase):
    def test_ranking_matches_cosine_similarity_to_the_average_vector(self) -> None:
        model = MusicRecommender().fit(varied_tracks())
        result = model.recommend_by_indices([1, 5, 9], k=4)

        matrix = model.preprocessor_.transform(
            model.tracks_[model.preprocessor_.feature_names_in_]
        )
        profile = matrix[[1, 5, 9]].mean(axis=0)
        scores = matrix @ profile / (
            np.linalg.norm(matrix, axis=1) * np.linalg.norm(profile)
        )
        scores[[1, 5, 9]] = -np.inf
        expected = np.argsort(-scores)[:4]
        self.assertEqual(result["id"].tolist(), [f"id-{i}" for i in expected])
        np.testing.assert_allclose(result["similarity"], scores[expected])
        self.assertEqual(result["rank"].tolist(), [1, 2, 3, 4])

    def test_one_song_matches_the_single_song_recommender(self) -> None:
        model = MusicRecommender().fit(varied_tracks())
        self.assertEqual(
            model.recommend_by_indices([2], k=5)["id"].tolist(),
            model.recommend_by_index(2, k=5)["id"].tolist(),
        )

    def test_song_order_does_not_change_results(self) -> None:
        model = MusicRecommender().fit(varied_tracks())
        self.assertEqual(
            model.recommend_by_indices([1, 5], k=5)["id"].tolist(),
            model.recommend_by_indices([5, 1, 5], k=5)["id"].tolist(),
        )

    def test_returns_full_count_even_beyond_the_index_neighbour_setting(self) -> None:
        model = MusicRecommender(n_neighbors=3).fit(varied_tracks())
        self.assertEqual(len(model.recommend_by_indices([0, 1, 2], k=20)), 20)

    def test_excludes_other_copies_of_liked_songs(self) -> None:
        tracks = varied_tracks()
        copy = tracks.iloc[[0]].assign(id="copy", name="SONG 0")
        model = MusicRecommender().fit(pd.concat([tracks, copy], ignore_index=True))
        self.assertNotIn("copy", model.recommend_by_indices([0, 1], k=25)["id"].tolist())

    def test_recommends_the_same_song_only_once(self) -> None:
        tracks = varied_tracks()
        copy = tracks.iloc[[7]].assign(id="copy")
        model = MusicRecommender().fit(pd.concat([tracks, copy], ignore_index=True))
        names = model.recommend_by_indices([0, 1], k=28)["name"].tolist()
        self.assertEqual(len(names), 28)
        self.assertEqual(len(set(names)), 28)

    def test_excludes_other_versions_of_a_liked_song(self) -> None:
        tracks = varied_tracks()
        versions = tracks.iloc[[0, 0, 0]].assign(
            id=["film", "live", "remaster"],
            name=['Song 0 - From "8 Mile" Soundtrack', "Song 0 (Live)", "Song 0 [Remastered]"],
        )
        model = MusicRecommender().fit(pd.concat([tracks, versions], ignore_index=True))
        for liked in (0, 30, 31, 32):
            names = model.recommend_by_indices([liked], k=29)["name"].tolist()
            self.assertEqual([n for n in names if n.startswith("Song 0")], [])

    def test_never_lists_two_versions_of_the_same_song(self) -> None:
        tracks = varied_tracks()
        versions = tracks.iloc[[7, 7]].assign(
            id=["live", "remaster"], name=["Song 7 (Live)", "Song 7 - Remastered 2011"]
        )
        model = MusicRecommender().fit(pd.concat([tracks, versions], ignore_index=True))
        result = model.recommend_by_indices([0, 1], k=28)
        self.assertEqual(len(result), 28)
        self.assertEqual(result["name"].str.startswith("Song 7").sum(), 1)

    def test_single_song_skips_versions_of_the_seed_and_repeats(self) -> None:
        tracks = varied_tracks()
        versions = tracks.iloc[[0, 0, 7, 7]].assign(
            id=["live0", "remaster0", "live7", "remaster7"],
            name=["Song 0 (Live)", "Song 0 - Remastered", "Song 7 (Live)", "Song 7 [2011]"],
        )
        model = MusicRecommender().fit(pd.concat([tracks, versions], ignore_index=True))
        for seed in (0, 30):
            names = model.recommend_by_index(seed, k=29)["name"]
            self.assertEqual(len(names), 29)
            self.assertFalse(names.str.startswith("Song 0").any())
            self.assertEqual(names.str.startswith("Song 7").sum(), 1)

    def test_spotify_seed_results_never_repeat_a_song(self) -> None:
        tracks = varied_tracks()
        versions = tracks.iloc[[7, 7]].assign(id=["live7", "remaster7"], name=["Song 7 (Live)", "Song 7 [2011]"])
        model = MusicRecommender().fit(pd.concat([tracks, versions], ignore_index=True))
        names = model.recommend_from_spotify_track({"id": "x", "duration_ms": 200_000}, k=30)["name"]
        self.assertEqual(len(names), 30)
        self.assertEqual(names.str.startswith("Song 7").sum(), 1)
        seed = {"id": "x", "name": "Song 7 - Single", "artists": [{"name": "Artist 7"}]}
        names = model.recommend_from_spotify_track(seed, k=29)["name"]
        self.assertEqual(len(names), 29)
        self.assertFalse(names.str.startswith("Song 7").any(), "the seed's own versions are skipped")

    def test_keeps_another_artists_song_with_the_same_title(self) -> None:
        tracks = varied_tracks()
        cover = tracks.iloc[[0]].assign(id="cover", artists="['Cover Band']")
        model = MusicRecommender().fit(pd.concat([tracks, cover], ignore_index=True))
        self.assertIn("cover", model.recommend_by_indices([0], k=5)["id"].tolist())

    def test_rejects_invalid_input(self) -> None:
        model = MusicRecommender().fit(varied_tracks())
        with self.assertRaises(ValueError):
            model.recommend_by_indices([], k=5)
        with self.assertRaises(ValueError):
            model.recommend_by_indices([1], k=0)
        with self.assertRaises(IndexError):
            model.recommend_by_indices([30], k=5)
        with self.assertRaises(IndexError):
            model.recommend_by_indices([-1], k=5)
