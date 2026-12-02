"""Named K-Means groups built from audio features only."""

import unittest

import numpy as np
import pandas as pd

from ds_music_reccomendation.sound_clusters import SOUND_FEATURES, SoundClusters


def grouped_tracks(per_group: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frames = []
    for name, overrides in {
        "speech": {"speechiness": 0.93},
        "live": {"liveness": 0.95},
        "loud": {"energy": 0.97, "loudness": -2.0, "acousticness": 0.01},
    }.items():
        frame = pd.DataFrame(
            {
                "acousticness": rng.uniform(0.3, 0.5, per_group),
                "danceability": rng.uniform(0.4, 0.6, per_group),
                "energy": rng.uniform(0.4, 0.6, per_group),
                "instrumentalness": rng.uniform(0.0, 0.1, per_group),
                "liveness": rng.uniform(0.1, 0.2, per_group),
                "loudness": rng.uniform(-12, -9, per_group),
                "speechiness": rng.uniform(0.03, 0.06, per_group),
                "tempo": rng.uniform(100, 130, per_group),
                "valence": rng.uniform(0.4, 0.6, per_group),
            }
        )
        for column, value in overrides.items():
            frame[column] = value + rng.normal(0, 0.01, per_group)
        frame["truth"] = name
        frame["year"] = 2000
        frame["popularity"] = 50
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


class SoundClusterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tracks = grouped_tracks()
        self.model = SoundClusters(n_clusters=3).fit(self.tracks)

    def test_names_describe_each_group(self) -> None:
        names = pd.Series(self.model.predict(self.tracks))
        expected = {"speech": "Spoken word", "live": "Live-sounding", "loud": "Loud and energetic"}
        for truth, name in expected.items():
            self.assertTrue((names[self.tracks["truth"] == truth] == name).all(), truth)

    def test_names_are_unique(self) -> None:
        self.assertEqual(len(set(self.model.names_)), 3)

    def test_uses_audio_features_only(self) -> None:
        changed = self.tracks.assign(year=1930, popularity=0, key=5, mode=1)
        self.assertEqual(list(self.model.predict(changed)), list(self.model.predict(self.tracks)))
        self.assertNotIn("year", SOUND_FEATURES)
        self.assertNotIn("popularity", SOUND_FEATURES)

    def test_zero_tempo_counts_as_missing(self) -> None:
        row = self.tracks.iloc[[0]].assign(tempo=0.0)
        self.assertEqual(self.model.predict(row)[0], "Spoken word")

    def test_profile_counts_every_song_and_lists_traits(self) -> None:
        profile = self.model.profile(self.tracks).set_index("Group")
        self.assertEqual(profile["Songs"].sum(), len(self.tracks))
        self.assertAlmostEqual(profile["Share"].sum(), 1.0)
        self.assertIn("speechiness", profile.loc["Spoken word", "Stands out for"])

    def test_same_result_every_time(self) -> None:
        again = SoundClusters(n_clusters=3).fit(self.tracks)
        self.assertEqual(again.names_, self.model.names_)

    def test_unnamed_groups_get_a_number(self) -> None:
        model = SoundClusters(n_clusters=8).fit(self.tracks)
        self.assertEqual(len(set(model.names_)), 8)


if __name__ == "__main__":
    unittest.main()
