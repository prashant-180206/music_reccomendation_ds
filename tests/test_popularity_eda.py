"""Summaries behind the popularity charts on the Data and process page."""

import unittest

import numpy as np
import pandas as pd

from ds_music_reccomendation.popularity_eda import (
    box_summary,
    feature_correlations,
    popularity_histogram,
    scatter_sample,
)


def tracks() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    years = np.repeat([1950, 1990, 2015], 200)
    energy = rng.random(len(years))
    # Popularity depends on year only, so energy has no link within a year.
    popularity = (years - 1950) // 2 + rng.integers(0, 10, len(years))
    return pd.DataFrame(
        {
            "year": years,
            "energy": energy + (years - 1950) / 100,
            "explicit": (np.arange(len(years)) % 3 == 0).astype(int),
            "popularity": popularity,
        }
    )


class HistogramTests(unittest.TestCase):
    def test_bins_cover_every_song_once(self) -> None:
        table = pd.DataFrame({"popularity": [0, 0, 4, 5, 99, 100]})
        hist = popularity_histogram(table)
        self.assertEqual(hist["songs"].sum(), 6)
        self.assertEqual(hist["popularity"].tolist()[0], "0")
        counts = dict(zip(hist["popularity"], hist["songs"]))
        self.assertEqual(counts["0"], 2, "zero gets its own bar")
        self.assertEqual(counts["1-4"], 1)
        self.assertEqual(counts["5-9"], 1)
        self.assertEqual(counts["95-100"], 2)

    def test_bars_stay_in_score_order(self) -> None:
        hist = popularity_histogram(pd.DataFrame({"popularity": [100, 50, 0]}))
        self.assertEqual(len(hist), 21)
        self.assertEqual(hist["popularity"].iloc[-1], "95-100")


class BoxTests(unittest.TestCase):
    def test_quartiles_match_pandas(self) -> None:
        table = tracks()
        boxes = box_summary(table, table["year"] // 10 * 10)
        row = boxes.set_index("group").loc[1990]
        values = table.loc[table["year"] == 1990, "popularity"]
        self.assertEqual(row["median"], values.median())
        self.assertEqual(row["q1"], values.quantile(0.25))
        self.assertEqual(row["q3"], values.quantile(0.75))
        self.assertEqual(row["songs"], 200)

    def test_whiskers_stay_inside_the_data(self) -> None:
        table = pd.DataFrame({"popularity": [10, 11, 12, 13, 90], "g": "a"})
        row = box_summary(table, table["g"]).iloc[0]
        self.assertEqual(row["low"], 10)
        self.assertEqual(row["high"], 13, "90 is an outlier beyond 1.5 IQR")


class CorrelationTests(unittest.TestCase):
    def test_year_driven_link_disappears_within_a_year(self) -> None:
        table = feature_correlations(tracks(), ["energy"]).set_index("feature")
        self.assertGreater(table.loc["energy", "all songs"], 0.5)
        self.assertLess(abs(table.loc["energy", "same year"]), 0.15)

    def test_matches_pearson_on_all_songs(self) -> None:
        table = tracks()
        result = feature_correlations(table, ["explicit"]).iloc[0]
        self.assertAlmostEqual(
            result["all songs"], table["explicit"].corr(table["popularity"])
        )


class SampleTests(unittest.TestCase):
    def test_sample_is_fixed_and_limited(self) -> None:
        table = tracks()
        first = scatter_sample(table, 100)
        self.assertEqual(len(first), 100)
        pd.testing.assert_frame_equal(first, scatter_sample(table, 100))
        self.assertEqual(sorted(first["decade"].unique()), ["1950s", "1990s", "2010s"])

    def test_small_tables_are_kept_whole(self) -> None:
        self.assertEqual(len(scatter_sample(tracks(), 10_000)), 600)


if __name__ == "__main__":
    unittest.main()
