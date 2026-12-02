"""Streamlit interface for the Spotify music recommender."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st

from ds_music_reccomendation.spotify import SpotifyAPIError
from ds_music_reccomendation.ui_models import load_model, load_search
from ds_music_reccomendation.ui_tracks import (
    album_artwork_url,
    artwork_for,
    load_spotify_client,
    render_card_grid,
    render_track_card,
)

__all__ = ["album_artwork_url", "parse_spotify_track_id", "run_app"]

_TRACK_ID_PATTERN = re.compile(r"^[A-Za-z0-9]{22}$")
_RANDOM_PICK_COUNT = 8
_LOGO_PATH = Path(__file__).with_name("assets") / "tune_finder_logo.svg"


def parse_spotify_track_id(value: str) -> str:
    """Extract a Spotify track ID from a track URL, URI, or raw ID."""

    value = value.strip()
    if _TRACK_ID_PATTERN.fullmatch(value):
        return value

    if value.startswith("spotify:"):
        parts = value.split(":")
        if len(parts) == 3 and parts[1] == "track" and _TRACK_ID_PATTERN.fullmatch(parts[2]):
            return parts[2]
        raise ValueError("Enter a Spotify track link, track URI, or 22-character track ID.")

    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and parsed.netloc.lower() == "open.spotify.com":
        match = re.fullmatch(r"/track/([A-Za-z0-9]{22})/?", parsed.path)
        if match:
            return match.group(1)

    raise ValueError("Enter a Spotify track link, track URI, or 22-character track ID.")


def main() -> None:
    st.title("Tune finder", icon=":material/graphic_eq:")
    st.subheader("Find your next favorite song")
    st.caption(
        "Discover tracks that match your taste, one great song at a time."
    )

    with st.sidebar:
        st.caption("Explore your Spotify catalogue and find your next repeat-worthy track.")
        st.link_button(
            "Open Spotify",
            "https://open.spotify.com",
            icon=":material/open_in_new:",
            width="stretch",
        )
        st.subheader("Pick a random track", icon=":material/shuffle:")

    try:
        model = load_model()
    except (FileNotFoundError, ValueError) as error:
        model = None
        st.sidebar.warning(str(error), icon=":material/warning:")
        st.sidebar.caption("Train the model with `uv run ds-music-train` to get started.")

    random_submitted = False
    random_track_id: str | None = None
    if model is not None and model.tracks_ is not None and not model.tracks_.empty:
        if "random_track_labels" not in st.session_state:
            sample_count = min(_RANDOM_PICK_COUNT, len(model.tracks_))
            sample = model.tracks_.sample(n=sample_count)
            st.session_state["random_track_labels"] = {
                str(track["id"]): (
                    f"{track['name']} — {track['primary_artist']} ({track['year']})"
                )
                for _, track in sample.iterrows()
            }
        labels = st.session_state["random_track_labels"]
        random_track_ids = list(labels)
        random_track_id = st.sidebar.selectbox(
            "Random songs",
            options=random_track_ids,
            format_func=labels.__getitem__,
            key="random_track_choice",
        )
        random_submitted = st.sidebar.button(
            "Find similar songs",
            key="recommend_random_track",
            type="primary",
            icon=":material/queue_music:",
            width="stretch",
        )
    elif model is not None:
        st.sidebar.info("The catalogue is empty, so there are no random tracks to show.")

    st.sidebar.caption(
        "Spotify API credentials enable album covers and searching outside the local catalogue."
    )
    if load_spotify_client() is None:
        st.sidebar.caption(
            "Add `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` as environment variables "
            "or Streamlit secrets."
        )

    st.subheader("Choose a starting track", icon=":material/search:")
    chosen_index: int | None = None
    with st.container(border=True):
        spotify_input = st.text_input(
            "Spotify track link or ID",
            placeholder="https://open.spotify.com/track/…",
            key="tune_link",
        )
        st.markdown("**Or search for a song or artist**")
        query = st.text_input(
            "Search the catalogue",
            placeholder="Blinding Lights Weeknd",
            key="tune_query",
            live=True,
        )
        matches = load_search().find(query, limit=20) if model is not None else []
        if query.strip() and not matches:
            st.warning(
                "No songs in the dataset match that search."
                + (" Spotify will be searched instead." if load_spotify_client() else "")
            )
        if matches:
            tracks = model.tracks_
            chosen_index = st.selectbox(
                "Matching songs",
                matches,
                format_func=lambda position: (
                    f"{tracks.iloc[position]['name']} — "
                    f"{tracks.iloc[position]['primary_artist']} ({tracks.iloc[position]['year']})"
                ),
                key="tune_match",
            )
        count = st.slider(
            "Number of recommendations", min_value=1, max_value=20, value=6, key="tune_count"
        )
        submitted = st.button(
            "Find similar songs",
            key="tune_recommend",
            type="primary",
            icon=":material/queue_music:",
            width="stretch",
        )

    if not submitted and not random_submitted:
        return
    if model is None or model.tracks_ is None:
        st.error("The recommendation model is unavailable.")
        st.info("Train the model first with `uv run ds-music-train`.")
        return

    if random_submitted:
        spotify_input = random_track_id or ""
        query = ""
    elif spotify_input.strip() and query.strip():
        st.error("Enter a Spotify link/ID or a search, not both.")
        return
    elif not spotify_input.strip() and not query.strip():
        st.error("Enter a Spotify track link/ID or search for a song.")
        return

    try:
        is_external_track = False
        if chosen_index is not None and not random_submitted:
            seed = model.tracks_.iloc[chosen_index]
            recommendations = model.recommend_by_index(chosen_index, k=count)
        elif spotify_input.strip():
            track_id = parse_spotify_track_id(spotify_input)
            matches = model.tracks_.index[
                model.tracks_["id"].astype(str) == track_id
            ]
            if not matches.empty:
                seed = model.tracks_.iloc[int(matches[0])]
                recommendations = model.recommend_by_index(int(matches[0]), k=count)
            else:
                client = load_spotify_client()
                if client is None:
                    raise SpotifyAPIError(
                        "Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET to search Spotify."
                    )
                seed = client.get_track(track_id)
                recommendations = model.recommend_from_spotify_track(seed, k=count)
                is_external_track = True
        else:
            client = load_spotify_client()
            if client is None:
                raise SpotifyAPIError(
                    "No songs in the dataset match that search. Set SPOTIFY_CLIENT_ID and "
                    "SPOTIFY_CLIENT_SECRET to search Spotify."
                )
            seed = client.search_track(query)
            recommendations = model.recommend_from_spotify_track(seed, k=count)
            is_external_track = True
    except (SpotifyAPIError, ValueError) as error:
        st.error(str(error))
        return

    if is_external_track:
        seed_id = str(seed["id"])
        seed_artists = seed.get("artists", [])
        if not isinstance(seed_artists, list):
            seed_artists = []
        seed_artist = ", ".join(
            str(artist["name"])
            for artist in seed_artists
            if isinstance(artist, Mapping) and artist.get("name")
        )
        seed_album = seed.get("album") or {}
        release_date = (
            seed_album.get("release_date", "unknown")
            if isinstance(seed_album, Mapping)
            else "unknown"
        )
        seed_year = str(release_date)[:4] if release_date != "unknown" else "Unknown year"
        seed_name = str(seed["name"])
    else:
        seed_id = str(seed["id"])
        seed_artist = str(seed["primary_artist"])
        seed_year = str(seed["year"])
        seed_name = str(seed["name"])

    artwork_by_id = artwork_for([seed_id, *recommendations["id"].astype(str).tolist()])

    st.header("Your starting track", icon=":material/headphones:")
    seed_column, _ = st.columns([1, 2])
    with seed_column:
        render_track_card(
            name=seed_name,
            artist=seed_artist or "Unknown artist",
            year=seed_year,
            track_id=seed_id,
            artwork_url=album_artwork_url(
                artwork_by_id.get(seed_id)
                or (seed if is_external_track and isinstance(seed, Mapping) else None)
            ),
        )

    st.header("Recommended for you", icon=":material/queue_music:")
    if is_external_track:
        st.caption(
            "The seed track is outside the local catalogue. Similarity is approximate because "
            "Spotify does not provide audio features through its supported API."
        )
    if recommendations.empty:
        st.info("No similar songs were found for this track.")
        return
    st.caption(
        "Similarity compares audio features. It is not an accuracy score. Other versions "
        "of a song (same title and main artist) are shown only once."
    )

    render_card_grid(recommendations, artwork_by_id)


def run_app() -> None:
    st.set_page_config(
        page_title="Tune finder",
        page_icon=":material/graphic_eq:",
        layout="wide",
    )
    st.logo(str(_LOGO_PATH), size="large", link="https://open.spotify.com")
    data_page = Path("app_pages") / "data_story.py"
    page = st.navigation(
        [
            st.Page(
                main,
                title="Tune finder",
                icon=":material/graphic_eq:",
                default=True,
                help="Search the local music catalogue or pick a random track to get similar songs.",
            ),
            st.Page(
                Path("app_pages") / "taste_profile.py",
                title="My taste",
                icon=":material/favorite:",
                help="Add several songs you like and get recommendations based on all of them.",
            ),
            st.Page(
                Path("app_pages") / "popularity_page.py",
                title="Popularity",
                icon=":material/trending_up:",
                help="Predict a song's popularity and compare the regression models.",
            ),
            st.Page(
                data_page,
                title="Data and process",
                icon=":material/account_tree:",
                help="Explore the source datasets, feature trends, clustering diagrams, and recommendation workflow.",
            ),
        ]
    )
    page.run()


if __name__ == "__main__":
    run_app()
