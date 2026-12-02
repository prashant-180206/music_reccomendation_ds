"""Render every page with small fitted models, so UI crashes fail the suite."""

import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ds_music_reccomendation.popularity import FULL, PopularityPredictor
from ds_music_reccomendation.recommender import MusicRecommender
from tests.test_popularity import popularity_tracks
from tests.test_taste_profile import varied_tracks

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "src" / "ds_music_reccomendation" / "app_pages"


class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recommender = MusicRecommender().fit(varied_tracks())
        cls.popularity = PopularityPredictor(n_estimators=5).fit(popularity_tracks())

    def setUp(self) -> None:
        import streamlit as st

        st.cache_resource.clear()

    def page(self, name: str) -> AppTest:
        return AppTest.from_file(str(PAGES / name), default_timeout=60)

    def ok(self, at: AppTest) -> None:
        self.assertEqual([e.value for e in at.exception], [])

    def models(self):
        return (
            patch.object(MusicRecommender, "load", return_value=self.recommender),
            patch.object(PopularityPredictor, "load", return_value=self.popularity),
        )

    def test_taste_page_add_recommend_and_remove(self) -> None:
        first, second = self.models()
        with first, second:
            at = self.page("taste_profile.py").run()
            self.ok(at)
            for song in ("Song 1", "Song 5"):
                at.text_input(key="taste_query").set_value(song).run()
                at.button(key="taste_add").click().run()
                self.ok(at)
            self.assertEqual(at.session_state["liked_ids"], ["id-1", "id-5"])
            at.button(key="taste_recommend").click().run()
            self.ok(at)
            self.assertTrue([m for m in at.metric if m.label == "Similarity"])
            at.button(key="taste_remove_id-1").click().run()
            self.ok(at)
            self.assertEqual(at.session_state["liked_ids"], ["id-5"])
            self.assertEqual(
                [m for m in at.metric if m.label == "Similarity"], [],
                "old results must not stay on screen",
            )

    def choose(self, at: AppTest, song: int) -> None:
        at.text_input(key="popularity_query").set_value(f"song {song} artist {song}").run()
        self.ok(at)
        at.button(key=f"popularity_pick_{song}").click().run()
        self.ok(at)

    def test_popularity_search_lists_best_matches_then_hides_them(self) -> None:
        first, second = self.models()
        with first, second:
            at = self.page("popularity_page.py").run()
            self.ok(at)
            picks = lambda: [b.label.replace("\\", "") for b in at.button if str(b.key).startswith("popularity_pick_")]
            self.assertEqual(picks(), [])
            at.text_input(key="popularity_query").set_value("song 7").run()
            self.assertEqual(picks(), ["Song 7 — Artist 7 (2000)"])
            at.button(key="popularity_pick_7").click().run()
            self.ok(at)
            self.assertEqual(picks(), [])
            self.assertIn("Song 7", [h.value for h in at.header])
            at.text_input(key="popularity_query").set_value("song 8").run()
            self.assertEqual(picks(), ["Song 8 — Artist 8 (2000)"])
            self.assertNotIn("Song 7", [h.value for h in at.header])
            at.text_input(key="popularity_query").set_value("zzzz").run()
            self.ok(at)
            self.assertEqual(picks(), [])
            self.assertTrue(any("No songs" in w.value for w in at.warning))

    def test_popularity_page_shows_the_unseen_song_score(self) -> None:
        first, second = self.models()
        with first, second:
            at = self.page("popularity_page.py").run()
            self.choose(at, 7)
            self.ok(at)
            metrics = {m.label: m.value for m in at.metric}
            score = self.popularity.catalogue_.loc["id-7", FULL]
            self.assertEqual(metrics["Predicted popularity"], f"{score:.0f} / 100")
            self.assertEqual(metrics["Actual popularity"], "7 / 100")

    def test_rank_is_never_higher_than_100_percent(self) -> None:
        first, second = self.models()
        with first, second:
            at = self.page("popularity_page.py").run()
            for song in (29, 28, 27):
                self.choose(at, song)
                self.ok(at)
                text = " ".join(m.value for m in at.markdown)
                self.assertNotIn("Higher than", text)
                self.assertRegex(text, r"Predicted rank: (top|bottom) [0-9.]+%")

    def test_page_admits_when_the_real_score_is_outside_the_range(self) -> None:
        first, second = self.models()
        table = self.popularity.catalogue_.copy()
        table.loc["id-29", ["low", "high"]] = [1.0, 2.0]
        table.loc["id-28", ["low", "high"]] = [0.0, 100.0]
        with first, second, patch.object(self.popularity, "catalogue_", table):
            at = self.page("popularity_page.py").run()
            for song, outside in ((29, True), (28, False)):
                self.choose(at, song)
                self.ok(at)
                text = " ".join(c.value for c in at.caption)
                self.assertEqual("outside the likely range" in text, outside)

    def test_results_show_accuracy_at_every_popularity_level(self) -> None:
        first, second = self.models()
        with first, second:
            at = self.page("popularity_page.py").run()
            tables = [d.value for d in at.dataframe if "Actual popularity" in d.value.columns]
            self.assertEqual(len(tables), 1)
            self.assertEqual(tables[0]["Songs"].sum(), len(self.recommender.tracks_))

    def test_popularity_page_predicts_a_custom_song(self) -> None:
        first, second = self.models()
        with first, second:
            at = self.page("popularity_page.py").run()
            at.button(key="predict_custom").click().run()
            self.ok(at)
            self.assertTrue(any(m.label == "Predicted popularity" for m in at.metric))

    def test_new_pages_explain_missing_models(self) -> None:
        error = FileNotFoundError("train first")
        with patch.object(MusicRecommender, "load", side_effect=error), patch.object(
            PopularityPredictor, "load", side_effect=error
        ):
            for name in ("taste_profile.py", "popularity_page.py"):
                at = self.page(name).run()
                self.ok(at)
                self.assertIn("train first", [e.value for e in at.error])

    def test_data_page_shows_popularity_charts(self) -> None:
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(1)
        n = 300
        songs = pd.DataFrame(
            {
                "name": [f"Song {i}" for i in range(n)],
                "year": rng.integers(1950, 2021, n),
                "popularity": rng.integers(0, 101, n),
                "explicit": rng.integers(0, 2, n),
                "duration_ms": rng.integers(100_000, 300_000, n),
                **{f: rng.random(n) for f in (
                    "acousticness", "danceability", "energy", "instrumentalness",
                    "liveness", "speechiness", "valence",
                )},
                "loudness": rng.uniform(-30, 0, n),
                "tempo": rng.uniform(60, 180, n),
            }
        )
        genres = songs.head(60).assign(genres=[f"genre {i}" for i in range(60)])
        years = songs.groupby("year").mean(numeric_only=True).reset_index()
        files = {
            "data.csv": songs,
            "data_w_genres.csv": genres,
            "data_by_artist.csv": genres,
            "data_by_genres.csv": genres,
            "data_by_year.csv": years,
        }
        with patch(
            "ds_music_reccomendation.data.read_dataset", side_effect=lambda f: files[f]
        ):
            at = self.page("data_story.py").run(timeout=180)
            self.ok(at)
            at.selectbox(key="popularity_scatter_feature").set_value("loudness").run(timeout=180)
        self.ok(at)
        scatter = [c for c in at.get("plotly_chart") if "Loudness" in c.proto.spec]
        self.assertEqual(len(scatter), 1, "scatter must follow the chosen characteristic")
        self.assertIn("What goes with popularity", [h.value for h in at.header])
        self.assertEqual(len(at.get("plotly_chart")), 6)
        tables = [d.value for d in at.dataframe if "Same year" in d.value.columns]
        self.assertEqual(len(tables), 1)
        self.assertIn("Energy", tables[0]["Feature"].tolist())
        groups = [d.value for d in at.dataframe if "Stands out for" in d.value.columns]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["Songs"].sum(), len(songs))
        self.assertEqual(len(groups[0]), 6)

    def test_whole_app_opens(self) -> None:
        first, second = self.models()
        with first, second:
            at = AppTest.from_file(str(PAGES.parent / "app.py"), default_timeout=60).run()
            self.ok(at)
            self.assertEqual(at.title[0].value, "Tune finder")

    def no_spotify(self):
        return patch.dict("os.environ", {"SPOTIFY_CLIENT_ID": "", "SPOTIFY_CLIENT_SECRET": ""})

    def app(self) -> AppTest:
        return AppTest.from_file(str(PAGES.parent / "app.py"), default_timeout=60)

    def test_tune_finder_search_lists_matches_and_recommends_the_chosen_one(self) -> None:
        first, second = self.models()
        with first, second, self.no_spotify():
            at = self.app().run()
            self.assertEqual(len([s for s in at.selectbox if s.key == "tune_match"]), 0)
            at.text_input(key="tune_query").set_value("Song 3").run()
            self.ok(at)
            choice = at.selectbox(key="tune_match")
            self.assertEqual(choice.value, 3)
            at.slider(key="tune_count").set_value(5)
            at.button(key="tune_recommend").click().run()
            self.ok(at)
            values = [m.value for m in at.metric if m.label == "Similarity"]
            expected = self.recommender.recommend_by_index(3, k=5)["similarity"]
            self.assertEqual(values, [f"{v:.1%}" for v in expected])
            self.assertIn("Song 3", [s.value for s in at.subheader])

    def test_tune_finder_link_still_works(self) -> None:
        first, second = self.models()
        with first, second, self.no_spotify():
            at = self.app().run()
            at.text_input(key="tune_link").set_value("https://open.spotify.com/track/" + "a" * 22).run()
            at.button(key="tune_recommend").click().run()
            self.ok(at)
            self.assertTrue(any("SPOTIFY_CLIENT_ID" in e.value for e in at.error))

    def test_tune_finder_explains_a_search_with_no_match(self) -> None:
        first, second = self.models()
        with first, second, self.no_spotify():
            at = self.app().run()
            at.text_input(key="tune_query").set_value("zzzz").run()
            self.ok(at)
            self.assertTrue(any("No songs" in w.value for w in at.warning))
            at.button(key="tune_recommend").click().run()
            self.ok(at)
            self.assertEqual([m for m in at.metric if m.label == "Similarity"], [])

    def test_taste_page_shows_recommendations_as_cards(self) -> None:
        first, second = self.models()
        with first, second, self.no_spotify():
            at = self.page("taste_profile.py").run()
            for song in ("Song 1", "Song 5"):
                at.text_input(key="taste_query").set_value(song).run()
                at.button(key="taste_add").click().run()
            at.button(key="taste_recommend").click().run()
            self.ok(at)
            expected = self.recommender.recommend_by_indices([1, 5], k=6)
            values = [m.value for m in at.metric if m.label == "Similarity"]
            self.assertEqual(values, [f"{v:.1%}" for v in expected["similarity"]])
            names = [s.value for s in at.subheader]
            for name in expected["name"]:
                self.assertIn(name, names)

    def test_streamlit_requirement_excludes_versions_that_crash(self) -> None:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn("streamlit>=1.67", project["project"]["dependencies"])


if __name__ == "__main__":
    unittest.main()
