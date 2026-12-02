"""Predict song popularity and explain how the regression models work."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import streamlit as st

from ds_music_reccomendation.popularity import FEATURE_SETS, FULL
from ds_music_reccomendation.ui_models import load_model, load_popularity_model, load_search

PROFILE = ["danceability", "energy", "valence", "acousticness", "speechiness", "liveness"]

st.title("Popularity", icon=":material/trending_up:")
st.caption("Can a song's characteristics predict how popular it is on Spotify?")

try:
    predictor = load_popularity_model()
    tracks = load_model().tracks_
    search_index = load_search()  # Built up front so the first search is instant.
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.info(
        "Train both models first with `uv run ds-music-train` and "
        "`uv run ds-music-train-popularity`."
    )
    st.stop()


def song_label(position: int) -> str:
    track = tracks.iloc[position]
    return f"{track['name']} — {track['primary_artist']} ({track['year']})"


def escape_markdown(text: str) -> str:
    """Show titles such as "*Girl" or "$ave" literally in button labels."""

    return re.sub(r"([\\`*_{}\[\]()#+\-.!~|>$:])", r"\\\1", text)


def pick_song(position: int, query: str) -> None:
    st.session_state["popularity_choice"] = (position, query)


@st.cache_data(show_spinner=False)
def list_artists(_tracks: pd.DataFrame, _model_id: int) -> list[str]:
    counts = _tracks.groupby("primary_artist")["popularity"].sum()
    return counts.sort_values(ascending=False).index.astype(str).tolist()


def verdict(score: float) -> str:
    above = (predictor.catalogue_[FULL] >= score).mean() * 100
    # Never show "top 0.0%".
    if above <= 50:
        return f"Predicted rank: top {max(above, 0.1):.1f}%"
    return f"Predicted rank: bottom {max(100 - above, 0.1):.1f}%"


def accuracy_by_level() -> pd.DataFrame:
    """Show how the unseen-song predictions do at each level of real popularity."""

    actual = tracks.set_index(tracks["id"].astype(str))["popularity"]
    scores = predictor.catalogue_.loc[predictor.catalogue_.index.intersection(actual.index)]
    actual = actual.loc[scores.index].astype(float)
    error = scores[FULL] - actual
    inside = (actual >= np.floor(scores["low"])) & (actual <= np.ceil(scores["high"]))
    rows = []
    for low, high in [(0, 0), (1, 19), (20, 39), (40, 59), (60, 74), (75, 89), (90, 100)]:
        mask = (actual >= low) & (actual <= high)
        if mask.any():
            rows.append(
                {
                    "Actual popularity": str(low) if low == high else f"{low}–{high}",
                    "Songs": int(mask.sum()),
                    "Average error": error[mask].abs().mean(),
                    "Usually too high / low": error[mask].mean(),
                    "Inside likely range": inside[mask].mean() * 100,
                }
            )
    return pd.DataFrame(rows)


def show_score(score: float, low: float, high: float) -> None:
    with st.container(border=True):
        st.metric("Predicted popularity", f"{score:.0f} / 100")
        st.progress(min(max(score / 100, 0.0), 1.0))
        st.markdown(f"**Likely between {low:.0f} and {high:.0f}** · {verdict(score)}")


def show_steps(scores: dict[str, float]) -> None:
    st.subheader("How the prediction was built")
    columns = st.columns(3)
    audio, year, full = (round(scores[features]) for features in FEATURE_SETS)

    def change(after: int, before: int) -> str | None:
        return f"{after - before:+d}" if after != before else None

    columns[0].metric("1. How it sounds", str(audio), border=True)
    columns[1].metric("2. + release year", str(year), change(year, audio), border=True)
    columns[2].metric(
        "3. + artist, genre, release", str(full), change(full, year), border=True
    )
    st.caption("Three models, each given more information. Step 3 is the final prediction.")


def show_song(position: int) -> None:
    track = tracks.iloc[position]
    scores = predictor.catalogue_.loc[str(track["id"])]
    actual = int(track["popularity"])
    st.header(escape_markdown(str(track["name"])))
    genre = "" if track["primary_genre"] == "unknown" else f" · {track['primary_genre']}"
    st.caption(f"{escape_markdown(str(track['primary_artist']))} · {track['year']}{genre}")

    left, right = st.columns(2)
    with left:
        show_score(scores[FULL], scores["low"], scores["high"])
    with right, st.container(border=True):
        st.metric("Actual popularity", f"{actual} / 100")
        st.progress(actual / 100)
        difference = round(scores[FULL]) - actual
        if difference == 0:
            st.markdown("**Spot on**")
        else:
            points = "point" if abs(difference) == 1 else "points"
            direction = "too high" if difference > 0 else "too low"
            st.markdown(f"**Prediction is {abs(difference)} {points} {direction}**")
    st.caption("This score comes from a model that was not trained on this song.")
    if not np.floor(scores["low"]) <= actual <= np.ceil(scores["high"]):
        similar = int((tracks["popularity"] >= actual).sum())
        note = f"The real score is outside the likely range. Only {similar:,} of "
        note += f"{len(tracks):,} songs reached {actual} or more, and the model "
        note += "underestimates rare hits like this."
        if actual < scores["low"]:
            note = "The real score is outside the likely range: the model overestimated it."
        elif actual < 75:
            note = "The real score is outside the likely range: the model underestimated it."
        st.caption(note)

    show_steps({features: float(scores[features]) for features in FEATURE_SETS})

    st.subheader("Sound compared with the average song")
    profile = pd.DataFrame(
        {
            "This song": track[PROFILE].astype(float),
            "Average song": tracks[PROFILE].mean(),
        }
    )
    profile.index = [name.capitalize() for name in PROFILE]
    st.bar_chart(
        profile, horizontal=True, stack=False, color=["#1ED760", "#6B7280"], sort=False
    )


@st.fragment
def search_song() -> None:
    query = st.text_input(
        "Search for a song",
        placeholder="Type a song, an artist, or both…",
        icon=":material/search:",
        key="popularity_query",
        live=True,
        autocomplete="off",
    ).strip()
    choice = st.session_state.get("popularity_choice")
    if choice is not None and choice[1] == query:
        show_song(choice[0])
        return
    if not query:
        st.info("Start typing. The best match for what you type comes first.")
        return
    matches = search_index.find(query)
    if not matches:
        st.warning("No songs in the dataset match that search.")
    for position in matches:
        st.button(
            escape_markdown(song_label(position)),
            key=f"popularity_pick_{position}",
            icon=":material/music_note:",
            width="stretch",
            on_click=pick_song,
            args=(position, query),
        )


song_tab, custom_tab, results_tab, help_tab = st.tabs(
    ["Predict for a song", "Create your own song", "Model results", "How it works"]
)

with song_tab:
    search_song()

with custom_tab:
    middle = tracks.median(numeric_only=True)
    with st.form("custom_song"):
        artist = st.selectbox(
            "Artist (optional)",
            list_artists(tracks, id(tracks)),
            index=None,
            placeholder="Unknown artist",
            filter_mode="contains",
        )
        left, right = st.columns(2)
        values: dict[str, object] = {}
        for index, feature in enumerate([*PROFILE, "instrumentalness"]):
            values[feature] = (left if index % 2 == 0 else right).slider(
                feature.capitalize(), 0.0, 1.0, round(float(middle[feature]), 2)
            )
        values["loudness"] = right.slider("Loudness (dB)", -60.0, 4.0, -8.0)
        values["tempo"] = left.slider("Tempo (BPM)", 30.0, 250.0, 120.0)
        minutes = right.slider("Duration (minutes)", 0.5, 15.0, 3.5)
        values["year"] = left.slider("Release year", 1921, 2020, 2015)
        keys = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"]
        values["key"] = keys.index(right.selectbox("Key", keys))
        values["mode"] = int(left.selectbox("Mode", ["Major", "Minor"]) == "Major")
        values["explicit"] = int(right.checkbox("Explicit"))
        values["duration_ms"] = minutes * 60_000
        submitted = st.form_submit_button(
            "Predict popularity", key="predict_custom", type="primary"
        )
    if submitted:
        genres: list[str] = []
        if artist is not None:
            genres = list(tracks.loc[tracks["primary_artist"] == artist, "genres"].iloc[0])
        values["artists"] = [artist] if artist is not None else []
        values["genres"] = genres
        row = pd.DataFrame([values])
        scores = {features: float(predictor.predict(row, features)[0]) for features in FEATURE_SETS}
        low, high = predictor.likely_range([scores[FULL]])
        show_score(scores[FULL], low[0], high[0])
        show_steps(scores)

with results_tab:
    table = predictor.metrics_
    best = table[
        (table["features"] == FULL) & (table["model"] == predictor.best_[FULL])
    ].iloc[0]
    columns = st.columns(3)
    columns[0].metric("R² (variation explained)", f"{best['R²']:.1%}", border=True)
    columns[1].metric("Typical error (MAE)", f"{best['MAE']:.1f} points", border=True)
    columns[2].metric("Inside range (all songs)", f"{predictor.range_coverage_:.0%}", border=True)
    st.caption(
        f"Final model: {predictor.best_[FULL]}, measured on "
        f"{len(predictor.test_ids_):,} songs kept out of training."
    )
    st.subheader("Accuracy at each popularity level")
    st.dataframe(
        accuracy_by_level(),
        hide_index=True,
        column_config={
            "Average error": st.column_config.NumberColumn(format="%.1f"),
            "Usually too high / low": st.column_config.NumberColumn(format="%+.1f"),
            "Inside likely range": st.column_config.NumberColumn(format="%.0f%%"),
        },
    )
    st.caption(
        "Every score comes from a model not trained on that song. Hits are rare and "
        "consistently underestimated, so the likely range is not reliable for them."
    )
    st.subheader("All models compared")
    st.dataframe(
        table.rename(columns={"features": "Features", "model": "Model"}),
        hide_index=True,
        height="content",
        column_config={
            name: st.column_config.NumberColumn(format=f"%.{digits}f")
            for name, digits in {"MAE": 2, "RMSE": 2, "R²": 3}.items()
        },
    )
    for features in FEATURE_SETS:
        if features == FULL:
            st.markdown(
                f"**{features}:** {predictor.best_[features]} is used. It averages Extra Trees "
                "and Gradient Boosting and gives popular songs more weight in training, which "
                "reduces the error on hits."
            )
            continue
        st.markdown(
            f"**{features}:** {predictor.best_[features]} is used, chosen on separate "
            "validation data."
        )
    st.subheader("Which characteristics matter most")
    features = st.radio("Feature set", FEATURE_SETS, horizontal=True)
    importance = predictor.importance_
    st.bar_chart(
        importance[importance["features"] == features].set_index("feature")["importance"],
        horizontal=True,
        sort="-importance",
        color="#1ED760",
    )
    st.caption(
        "How much R² drops when one characteristic is shuffled. This shows association, "
        "not cause."
    )

with help_tab:
    st.markdown(
        f"""
**What is popularity?** Spotify's 0–100 score, based mostly on how much a song has been
played recently. Older songs usually score lower, even famous ones.

**How is it predicted?** Regression models learn patterns from songs with known scores:

1. **How it sounds:** energy, danceability, acousticness and so on.
2. **Release year:** newer songs tend to score higher.
3. **Artist, genre and release details:** how the artist's and genre's *other* songs did
   compared with their era, plus the release date and title clues such as "Live".

**Why is the prediction not exact?** Marketing, playlists and trends are not in the
dataset. The biggest hits are usually predicted too low because they are rare.

**What does the likely range mean?** On songs the model had not seen, the real score fell
inside this range {predictor.range_coverage_:.0%} of the time overall, but far less often for
hits. See "Accuracy at each popularity level" under Model results.

**Is it cheating?** No. Each song's score comes from a model trained without that song or
its other versions, such as remasters and live takes (matched by title and main artist).
"""
    )
