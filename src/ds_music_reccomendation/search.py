"""Song search that puts the best match for what was typed first."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

# Words that mark a different recording. Remasters are the same recording.
_OTHER_VERSION = re.compile(
    r"\b(remix|mix|live|version|edit|acoustic|instrumental|karaoke|demo|vs|cover|session|"
    r"sessions|unplugged|singles|slowed|reprise|interlude|mixed|rehearsal|commentary)\b"
)


def _clean(text: object) -> str:
    """Ignore case, accents, apostrophes and punctuation."""

    value = unicodedata.normalize("NFKD", str(text).casefold())
    value = "".join(letter for letter in value if not unicodedata.combining(letter))
    value = re.sub(r"['’‘`´]", "", value)
    value = re.sub(r"\$(?=[a-z])|(?<=[a-z])\$", "s", value)
    return " ".join(re.sub(r"[^\w]+|_", " ", value).split())


def _split_title(name: object) -> tuple[str, bool]:
    """Return the plain title and whether the rest marks another version."""

    text = str(name)
    base = re.sub(r"\s*[\(\[].*?[\)\]]", "", text)
    base = re.sub(r"\s+-\s.*$", "", base).strip()
    if not _clean(base):
        return _clean(text), False
    extras = " ".join(re.findall(r"[\(\[].*?[\)\]]|\s-\s.*$", text))
    return _clean(base), bool(_OTHER_VERSION.search(_clean(extras)))


class SongSearch:
    """An index of every song in a catalogue, built once and searched many times."""

    def __init__(self, tracks: pd.DataFrame) -> None:
        self._raw = [str(name).strip().casefold() for name in tracks["name"]]
        self._titles = [_clean(name) for name in tracks["name"]]
        self._artists = [_clean(name) for name in tracks["primary_artist"]]
        split = [_split_title(name) for name in tracks["name"]]
        self._bases = [base for base, _ in split]
        self._is_version = [version for _, version in split]
        self._popularity = tracks["popularity"].tolist()
        self._text = [
            f" {title} {artist} " for title, artist in zip(self._titles, self._artists)
        ]

    def _tier(self, row: int, query: str, words: list[str]) -> int:
        """Grade a match from 0 (exactly what was typed) to 7 (loose)."""

        base, title, artist = self._bases[row], self._titles[row], self._artists[row]
        if query in (base, title):
            return 0
        if base and f" {base} " in f" {query} ":
            rest = f" {query} ".replace(f" {base} ", " ", 1).split()
            artist_words = artist.split()
            if rest and all(any(a.startswith(word) for a in artist_words) for word in rest):
                return 1
        if query == artist or artist == f"the {query}":
            return 2
        if f"{title} ".startswith(f"{query} "):
            return 3
        if f" {query} " in f" {title} ":
            return 4
        if title.startswith(query):
            return 5
        text = self._text[row]
        if all(f" {word} " in text for word in words):
            return 5
        if all(f" {word} " in text for word in words[:-1]) and f" {words[-1]}" in text:
            return 6
        return 7

    def find(self, query: str, limit: int = 8) -> list[int]:
        """Return row positions of the best matches, each song only once."""

        cleaned = _clean(query)
        if not cleaned:
            symbols = str(query).strip().casefold()
            found = [row for row, name in enumerate(self._raw) if symbols and symbols in name]
            tiers = {row: 0 if self._raw[row] == symbols else 3 for row in found}
        else:
            words = cleaned.split()
            found = list(range(len(self._text)))
            for word in words:
                found = [row for row in found if word in self._text[row]]
            tiers = {row: self._tier(row, cleaned, words) for row in found}
            # Someone typing "adele" wants the famous singer, not an obscure song "Adèle".
            best = {0: -1, 2: -1}
            for row, tier in tiers.items():
                if tier in best:
                    best[tier] = max(best[tier], self._popularity[row])
            if best[2] > best[0]:
                tiers = {row: -1 if tier == 2 else tier for row, tier in tiers.items()}
            # Matches inside a word ("wap" in "swap") are noise when better ones exist.
            if any(tier < 7 for tier in tiers.values()):
                found = [row for row in found if tiers[row] < 7]

        found.sort(key=lambda row: (tiers[row], self._is_version[row], -self._popularity[row]))
        results: list[int] = []
        seen: set[tuple[str, str]] = set()
        for row in found:
            key = (self._titles[row] or self._raw[row], self._artists[row])
            if key not in seen:
                seen.add(key)
                results.append(row)
            if len(results) == limit:
                break
        return results
