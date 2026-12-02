"""Cached model loaders shared by every page of the Streamlit app."""

from __future__ import annotations

import streamlit as st

from .popularity import PopularityPredictor
from .recommender import MusicRecommender
from .search import SongSearch


@st.cache_resource(show_spinner="Loading the recommendation model...")
def load_model() -> MusicRecommender:
    """Load the trained recommender once per Streamlit process."""

    return MusicRecommender.load()


@st.cache_resource(show_spinner="Preparing the song search...")
def load_search() -> SongSearch:
    """Build the song search index once per Streamlit process."""

    return SongSearch(load_model().tracks_)


@st.cache_resource(show_spinner="Loading the popularity model...")
def load_popularity_model() -> PopularityPredictor:
    """Load the trained popularity models once per Streamlit process."""

    return PopularityPredictor.load()
