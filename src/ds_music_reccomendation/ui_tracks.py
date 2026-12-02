"""Spotify client, album covers and song cards shared by the app's pages."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from .spotify import SpotifyAPIError, SpotifyClient


def _read_secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        value = None
    return str(value) if value else None


@st.cache_resource
def load_spotify_client() -> SpotifyClient | None:
    """Create one reusable Spotify client from Streamlit secrets or environment."""

    client_id = _read_secret("SPOTIFY_CLIENT_ID") or os.getenv("SPOTIFY_CLIENT_ID")
    client_secret = _read_secret("SPOTIFY_CLIENT_SECRET") or os.getenv(
        "SPOTIFY_CLIENT_SECRET"
    )
    if not client_id or not client_secret:
        return None
    return SpotifyClient(client_id=client_id, client_secret=client_secret)


@st.cache_data(ttl="1h", max_entries=128, show_spinner=False)
def fetch_spotify_tracks(track_ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Fetch and cache Spotify metadata used for album artwork."""

    client = load_spotify_client()
    if client is None:
        raise SpotifyAPIError(
            "Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET to load album artwork."
        )
    tracks = client.get_tracks(track_ids)
    return {str(track["id"]): track for track in tracks if track.get("id")}


def artwork_for(track_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Spotify metadata for these songs, or nothing (with a warning) if unavailable."""

    if load_spotify_client() is None or not track_ids:
        return {}
    try:
        return fetch_spotify_tracks(tuple(dict.fromkeys(track_ids)))
    except SpotifyAPIError as error:
        st.warning(
            f"Album artwork could not be loaded: {error}",
            icon=":material/image_not_supported:",
        )
        return {}


def album_artwork_url(track: Mapping[str, Any] | None) -> str | None:
    """Return the first available album image URL for a Spotify track."""

    if track is None:
        return None
    album = track.get("album")
    if not isinstance(album, Mapping):
        return None
    images = album.get("images")
    if not isinstance(images, list):
        return None
    for image in images:
        if isinstance(image, Mapping) and isinstance(image.get("url"), str):
            return image["url"]
    return None


def render_track_card(
    *,
    name: str,
    artist: str,
    year: str,
    track_id: str,
    artwork_url: str | None,
    similarity: float | None = None,
    genre: str | None = None,
) -> None:
    """Render a track with album art, useful metadata, and a Spotify link."""

    with st.container(border=True):
        if artwork_url:
            st.image(
                artwork_url,
                width="stretch",
                alt=f"Album cover for {name} by {artist}",
            )
        else:
            st.markdown(":material/album:")
        st.subheader(name)
        details = [artist, year]
        if genre and genre != "unknown":
            details.append(genre)
        st.caption(" · ".join(details))
        if similarity is not None:
            st.metric("Similarity", f"{similarity:.1%}")
        st.link_button(
            "Open in Spotify",
            f"https://open.spotify.com/track/{track_id}",
            icon=":material/open_in_new:",
            width="stretch",
        )


def render_card_grid(
    tracks: pd.DataFrame, artwork_by_id: Mapping[str, Mapping[str, Any]], per_row: int = 3
) -> None:
    """Show recommended catalogue songs as rows of cards."""

    for start in range(0, len(tracks), per_row):
        columns = st.columns(per_row)
        for column, (_, track) in zip(columns, tracks.iloc[start : start + per_row].iterrows()):
            track_id = str(track["id"])
            with column:
                render_track_card(
                    name=str(track["name"]),
                    artist=str(track["primary_artist"]),
                    year=str(track["year"]),
                    track_id=track_id,
                    artwork_url=album_artwork_url(artwork_by_id.get(track_id)),
                    similarity=float(track["similarity"]),
                    genre=str(track["primary_genre"]),
                )
