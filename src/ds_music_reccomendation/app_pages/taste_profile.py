"""Recommend songs from several songs the user likes."""

from __future__ import annotations

import streamlit as st

from ds_music_reccomendation.ui_models import load_model, load_search
from ds_music_reccomendation.ui_tracks import album_artwork_url, artwork_for, render_card_grid

st.title("My taste", icon=":material/favorite:")
st.caption(
    "Add songs you like. Their audio features are averaged into one taste profile, "
    "and the songs closest to that profile are recommended."
)

try:
    model = load_model()
    search_index = load_search()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.info("Train the model first with `uv run ds-music-train`.")
    st.stop()

tracks = model.tracks_
liked: list[str] = st.session_state.setdefault("liked_ids", [])


def label(position: int) -> str:
    track = tracks.iloc[position]
    return f"{track['name']} — {track['primary_artist']} ({track['year']})"


def add_song(track_id: str) -> None:
    if track_id not in st.session_state["liked_ids"]:
        st.session_state["liked_ids"] = [*st.session_state["liked_ids"], track_id]


def remove_song(track_id: str) -> None:
    st.session_state["liked_ids"] = [
        song for song in st.session_state["liked_ids"] if song != track_id
    ]


query = st.text_input(
    "Search for a song or artist", placeholder="Blinding Lights Weeknd", key="taste_query", live=True
)
matches = search_index.find(query, limit=20)
if query.strip() and not matches:
    st.warning("No songs in the dataset match that search.")
if matches:
    choice = st.selectbox("Matching songs", matches, format_func=label)
    st.button(
        "Add to my songs",
        key="taste_add",
        icon=":material/add:",
        on_click=add_song,
        args=(str(tracks.iloc[choice]["id"]),),
    )

st.header("Songs you like")
position_of = {
    str(track_id): position
    for position, track_id in enumerate(tracks["id"])
    if str(track_id) in liked
}
liked = [track_id for track_id in liked if track_id in position_of]
if not liked:
    st.info("Add at least one song to get recommendations. Two or more work best.")
    st.stop()

liked_covers = artwork_for(liked)
for track_id in liked:
    with st.container(border=True):
        cover_column, name_column, button_column = st.columns(
            [1, 8, 2], vertical_alignment="center"
        )
        cover = album_artwork_url(liked_covers.get(track_id))
        if cover:
            cover_column.image(cover, width=56)
        else:
            cover_column.markdown(":material/album:")
        track = tracks.iloc[position_of[track_id]]
        name_column.markdown(f"**{track['name']}**  \n{track['primary_artist']} · {track['year']}")
        button_column.button(
            "Remove",
            key=f"taste_remove_{track_id}",
            on_click=remove_song,
            args=(track_id,),
            icon=":material/close:",
            width="stretch",
        )

count = st.slider("Number of recommendations", min_value=1, max_value=20, value=6)
if st.button(
    "Recommend songs", key="taste_recommend", type="primary", icon=":material/queue_music:"
):
    try:
        results = model.recommend_by_indices([position_of[song] for song in liked], k=count)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    st.header("Recommended for you", icon=":material/queue_music:")
    st.caption("Similarity compares audio features. It is not an accuracy score.")
    if results.empty:
        st.info("No similar songs were found.")
        st.stop()
    render_card_grid(results, artwork_for(results["id"].astype(str).tolist()))
