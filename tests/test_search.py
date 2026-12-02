import unittest

import pandas as pd

from ds_music_reccomendation.search import SongSearch

SONGS = [
    ("WAP (feat. Megan Thee Stallion)", "Cardi B", 96),
    ("679 (feat. Remy Boyz)", "Fetty Wap", 80),
    ("Swap Meet", "Nirvana", 99),
    ("Summertime Sadness (Lana Del Rey Vs. Cedric Gervais) - Cedric Gervais Remix", "Lana Del Rey", 74),
    ("Summertime Sadness", "Lana Del Rey", 63),
    ("Summertime Sadness", "Lana Del Rey", 50),
    ("Blinding Lights", "The Weeknd", 96),
    ("City Of Blinding Lights", "U2", 60),
    ("Monster (Shawn Mendes & Justin Bieber)", "Shawn Mendes", 87),
    ("Monster", "Skillet", 70),
    ("Popular Monster", "Falling In Reverse", 75),
    ("Little Talks", "Of Monsters and Men", 78),
    ("Halo", "Beyoncé", 80),
    ("Formation", "Beyoncé", 60),
    ("Don't Stop Me Now - Remastered 2011", "Queen", 79),
    ("Don't Stop Me Now", "Cover Band", 5),
    ("???", "Symbols", 10),
    ("夜に駆ける", "YOASOBI", 70),
    ("One", "U2", 60),
    ("One Kiss", "Calvin Harris", 85),
    ("Someone Like You", "Adele", 90),
]


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tracks = pd.DataFrame(SONGS, columns=["name", "primary_artist", "popularity"])
        cls.search = SongSearch(cls.tracks)

    def find(self, query: str, limit: int = 8) -> list[tuple[str, str]]:
        rows = self.tracks.iloc[self.search.find(query, limit)]
        return list(zip(rows["name"], rows["primary_artist"]))

    def test_original_comes_before_its_remix(self) -> None:
        for query in ("summertime sadness", "summertime sad", "Summertime"):
            found = [name for name, _ in self.find(query)]
            self.assertEqual(found[0], "Summertime Sadness")
            self.assertIn("Remix", found[1])
            self.assertEqual(len(found), 2, "repeated copies must be hidden")

    def test_exact_title_with_a_feature_credit_comes_first(self) -> None:
        found = self.find("wap")
        self.assertEqual(found[0][1], "Cardi B")
        self.assertEqual(found[1][1], "Fetty Wap")
        self.assertNotIn(("Swap Meet", "Nirvana"), found)

    def test_exact_titles_beat_longer_titles_then_popularity_decides(self) -> None:
        found = [artist for _, artist in self.find("monster")]
        self.assertEqual(found[:3], ["Shawn Mendes", "Skillet", "Falling In Reverse"])

    def test_title_and_artist_together_in_either_order(self) -> None:
        for query in ("blinding lights weeknd", "weeknd blinding lights", "blinding lights the week"):
            self.assertEqual(self.find(query), [("Blinding Lights", "The Weeknd")])

    def test_accents_case_and_punctuation_do_not_matter(self) -> None:
        self.assertEqual([n for n, _ in self.find("BEYONCE")], ["Halo", "Formation"])
        self.assertEqual(self.find("dont stop me now")[0][1], "Queen")
        self.assertEqual(self.find("don’t stop me now")[0][1], "Queen")

    def test_remaster_of_the_famous_song_beats_an_obscure_cover(self) -> None:
        self.assertEqual([a for _, a in self.find("don't stop me now")], ["Queen", "Cover Band"])

    def test_partly_typed_word(self) -> None:
        self.assertEqual(self.find("blind")[0], ("Blinding Lights", "The Weeknd"))

    def test_exact_short_title_beats_popular_longer_title(self) -> None:
        self.assertEqual([n for n, _ in self.find("one")], ["One", "One Kiss"])

    def test_loose_matches_appear_only_when_nothing_better_exists(self) -> None:
        self.assertEqual(self.find("wap eet"), [("Swap Meet", "Nirvana")])

    def test_symbols_and_other_alphabets(self) -> None:
        self.assertEqual(self.find("???"), [("???", "Symbols")])
        self.assertEqual(self.find("夜に")[0][1], "YOASOBI")

    def test_blank_and_unknown(self) -> None:
        self.assertEqual(self.find(""), [])
        self.assertEqual(self.find("   "), [])
        self.assertEqual(self.find("zzzzqq"), [])

    def test_limit(self) -> None:
        self.assertEqual(len(self.find("monster", limit=2)), 2)

    def test_positions_are_row_numbers_even_with_another_index(self) -> None:
        shifted = self.tracks.set_index(pd.Index(range(100, 100 + len(self.tracks))))
        self.assertEqual(SongSearch(shifted).find("halo"), [12])


class FamousArtistTests(unittest.TestCase):
    @staticmethod
    def names(query: str, *songs: tuple[str, str, int]) -> list[str]:
        tracks = pd.DataFrame(songs, columns=["name", "primary_artist", "popularity"])
        return tracks.iloc[SongSearch(tracks).find(query)]["name"].tolist()

    def test_famous_artist_beats_an_obscure_song_with_that_title(self) -> None:
        found = self.names("adele", ("Adèle", "Bourvil", 14), ("Hello", "Adele", 79))
        self.assertEqual(found, ["Hello", "Adèle"])

    def test_famous_song_beats_an_obscure_artist_with_that_name(self) -> None:
        found = self.names("heather", ("Cover", "Heather", 10), ("Heather", "Conan Gray", 93))
        self.assertEqual(found, ["Heather", "Cover"])

    def test_obscure_longer_word_does_not_beat_a_whole_word_match(self) -> None:
        found = self.names("wap", ("Wapas Lele", "A", 0), ("Trap Queen", "Fetty Wap", 80))
        self.assertEqual(found, ["Trap Queen", "Wapas Lele"])

    def test_dollar_sign_is_read_as_s(self) -> None:
        for query in ("$ave", "save dat"):
            self.assertEqual(
                self.names(query, ("$ave Dat Money", "Lil Dicky", 66), ("Aventura", "B", 73)),
                ["$ave Dat Money"],
            )

    def test_title_being_typed_beats_the_same_letters_in_a_credit(self) -> None:
        found = self.names(
            "lev", ("Hearts (feat. Adam Levine)", "Gym", 80), ("Level Up", "Ciara", 60)
        )
        self.assertEqual(found, ["Level Up", "Hearts (feat. Adam Levine)"])
