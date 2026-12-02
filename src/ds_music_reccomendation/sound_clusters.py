"""K-Means groups of songs built from audio features only, with readable names.

Year, popularity, key, mode and genre are deliberately left out, so a group
describes how songs sound. The groups overlap a lot (silhouette about 0.2 on
the full catalogue), so treat them as rough groups, not clear-cut types.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

SOUND_FEATURES = [
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
]

# The trait that stands out most in a group's centre picks its name.
_NAMES = {
    ("speechiness", 1): "Spoken word",
    ("liveness", 1): "Live-sounding",
    ("instrumentalness", 1): "Quiet instrumental",
    ("acousticness", 1): "Soft acoustic",
    ("energy", -1): "Soft acoustic",
    ("loudness", -1): "Soft acoustic",
    ("energy", 1): "Loud and energetic",
    ("loudness", 1): "Loud and energetic",
    ("acousticness", -1): "Loud and energetic",
    ("danceability", 1): "Upbeat and danceable",
    ("valence", 1): "Upbeat and danceable",
    ("valence", -1): "Dark and moody",
    ("danceability", -1): "Slow and calm",
    ("tempo", 1): "Fast tempo",
    ("tempo", -1): "Slow tempo",
}


def _audio(tracks: pd.DataFrame) -> pd.DataFrame:
    audio = tracks[SOUND_FEATURES].astype(float)
    return audio.assign(tempo=audio["tempo"].replace(0.0, np.nan))


class SoundClusters:
    """Standardise audio features, run K-Means and name each group."""

    def __init__(self, n_clusters: int = 6, random_state: int = 42) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, tracks: pd.DataFrame) -> "SoundClusters":
        audio = _audio(tracks)
        self.medians_ = audio.median()
        self.scaler_ = StandardScaler().fit(audio.fillna(self.medians_))
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, n_init=10, random_state=self.random_state
        ).fit(self._scaled(tracks))
        self.centres_ = pd.DataFrame(self.kmeans_.cluster_centers_, columns=SOUND_FEATURES)
        self.names_ = self._name_groups()
        return self

    def _scaled(self, tracks: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(_audio(tracks).fillna(self.medians_))

    def _name_groups(self) -> list[str]:
        names: list[str | None] = [None] * self.n_clusters
        # Groups with the most distinctive centre choose first.
        order = np.argsort(-self.centres_.abs().max(axis=1).to_numpy())
        for group in order:
            centre = self.centres_.iloc[group]
            for feature in centre.abs().sort_values(ascending=False).index:
                name = _NAMES.get((feature, 1 if centre[feature] > 0 else -1))
                if name is not None and name not in names:
                    names[group] = name
                    break
        return [name or f"Group {index + 1}" for index, name in enumerate(names)]

    def labels(self, tracks: pd.DataFrame) -> np.ndarray:
        """Group number for each song."""

        return self.kmeans_.predict(self._scaled(tracks))

    def predict(self, tracks: pd.DataFrame) -> np.ndarray:
        """Group name for each song."""

        return np.asarray(self.names_, dtype=object)[self.labels(tracks)]

    def scaled(self, tracks: pd.DataFrame) -> np.ndarray:
        """Standardised audio features, as the groups see them (for PCA maps)."""

        return self._scaled(tracks)

    def traits(self, group: int, limit: int = 3) -> str:
        """The audio features that differ most from the average song."""

        centre = self.centres_.iloc[group]
        strongest = centre.abs().sort_values(ascending=False).index[:limit]
        return ", ".join(
            f"{'high' if centre[feature] > 0 else 'low'} {feature}" for feature in strongest
        )

    def profile(self, tracks: pd.DataFrame) -> pd.DataFrame:
        """One row per group: size, era, popularity and standout traits."""

        labels = self.labels(tracks)
        rows = []
        for group, name in enumerate(self.names_):
            members = tracks[labels == group]
            rows.append(
                {
                    "Group": name,
                    "Songs": len(members),
                    "Share": len(members) / len(tracks),
                    "Median year": members["year"].median() if len(members) else np.nan,
                    "Average popularity": members["popularity"].mean() if len(members) else np.nan,
                    "Stands out for": self.traits(group),
                }
            )
        return pd.DataFrame(rows).sort_values("Songs", ascending=False, ignore_index=True)
