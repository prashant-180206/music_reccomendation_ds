"""Small summaries of what goes with popularity, used by the Data and process page."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

POPULARITY = "popularity"


def popularity_histogram(tracks: pd.DataFrame) -> pd.DataFrame:
    """Count songs per popularity band: 0 alone, then 1-4, 5-9, ... 95-100."""

    edges = [0, 1, *range(5, 100, 5), 101]
    labels = ["0", "1-4", *[f"{low}-{low + 4}" for low in range(5, 95, 5)], "95-100"]
    bands = pd.cut(tracks[POPULARITY], bins=edges, labels=labels, right=False)
    counts = bands.value_counts(sort=False).reindex(labels, fill_value=0)
    return pd.DataFrame({POPULARITY: labels, "songs": counts.to_numpy()})


def box_summary(tracks: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Quartiles and 1.5 IQR whiskers of popularity for each group."""

    rows = []
    for group, values in tracks[POPULARITY].groupby(groups, sort=True):
        q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
        reach = 1.5 * (q3 - q1)
        inside = values[(values >= q1 - reach) & (values <= q3 + reach)]
        rows.append(
            {
                "group": group,
                "songs": len(values),
                "low": inside.min(),
                "q1": q1,
                "median": median,
                "q3": q3,
                "high": inside.max(),
            }
        )
    return pd.DataFrame(rows)


def feature_correlations(tracks: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Pearson correlation with popularity, across all songs and within each year.

    "Same year" subtracts each year's average from every column first, so a link
    that only exists because newer songs differ from older ones disappears.
    """

    columns = [*features, POPULARITY]
    data = tracks[columns].astype(float)
    within = data - data.groupby(tracks["year"]).transform("mean")
    return pd.DataFrame(
        {
            "feature": list(features),
            "all songs": [data[f].corr(data[POPULARITY]) for f in features],
            "same year": [within[f].corr(within[POPULARITY]) for f in features],
        }
    )


def scatter_sample(tracks: pd.DataFrame, size: int, seed: int = 42) -> pd.DataFrame:
    """A fixed random sample with a decade label, small enough to draw quickly."""

    sample = tracks.sample(n=min(size, len(tracks)), random_state=seed).copy()
    sample["decade"] = (sample["year"].astype(int) // 10 * 10).astype(str) + "s"
    return sample.sort_values("year", kind="stable")
