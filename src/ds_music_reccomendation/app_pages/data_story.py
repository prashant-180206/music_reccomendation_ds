"""Explore the Spotify data and the recommendation workflow."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from ds_music_reccomendation.data import read_dataset
from ds_music_reccomendation.sound_clusters import SoundClusters
from ds_music_reccomendation.popularity_eda import (
    box_summary,
    feature_correlations,
    popularity_histogram,
    scatter_sample,
)

_GREEN = "#1ED760"
_SCATTER_SAMPLE_SIZE = 5_000
_POPULARITY_FEATURES = [
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
    "explicit",
]
_SOUND_FEATURES = [
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "valence",
]
_GENRE_FEATURES = ["valence", "energy", "danceability", "acousticness"]
_SONG_SAMPLE_SIZE = 20_000
_SOUND_GROUPS = 6


@st.cache_data(max_entries=5, show_spinner="Loading the Spotify datasets...")
def load_analysis_dataset(filename: str) -> pd.DataFrame:
    """Load a source dataset once for the analysis page."""

    return read_dataset(filename)


def box_figure(boxes: pd.DataFrame, title: str, color: str | None = None) -> go.Figure:
    """Draw box plots from precomputed quartiles, so no raw song list is sent."""

    figure = go.Figure()
    palette = [_GREEN, "#7B61FF"]
    groups = [(None, boxes)] if color is None else list(boxes.groupby(color, sort=False))
    for index, (name, part) in enumerate(groups):
        figure.add_trace(
            go.Box(
                x=part["group"].astype(str),
                q1=part["q1"],
                median=part["median"],
                q3=part["q3"],
                lowerfence=part["low"],
                upperfence=part["high"],
                name=name or "Songs",
                marker_color=palette[index % len(palette)],
                boxpoints=False,
                customdata=part["songs"],
            )
        )
    figure.update_layout(
        boxmode="group",
        showlegend=color is not None,
        xaxis_title=title,
        yaxis_title="Popularity",
        yaxis_range=[0, 100],
    )
    return figure


@st.cache_resource(show_spinner="Grouping songs by sound...")
def load_sound_clusters() -> SoundClusters:
    """Fit the named audio-only groups once per Streamlit process."""

    return SoundClusters(n_clusters=_SOUND_GROUPS).fit(load_analysis_dataset("data.csv"))


@st.cache_data(max_entries=1, show_spinner=False)
def build_genre_projection() -> pd.DataFrame:
    """Place genre averages on a t-SNE map, coloured by their nearest sound group."""

    genre_data = load_analysis_dataset("data_by_genres.csv")
    groups = load_sound_clusters()
    scaled = groups.scaled(genre_data)
    coordinates = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=min(30.0, len(genre_data) - 1),
        random_state=42,
    ).fit_transform(scaled)
    return pd.DataFrame(
        {
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
            "genre": genre_data["genres"].astype(str),
            "group": groups.predict(genre_data),
        }
    )


@st.cache_data(max_entries=1, show_spinner=False)
def build_song_projection() -> pd.DataFrame:
    """Place a fixed sample of songs on a PCA map of the audio features."""

    tracks = load_analysis_dataset("data.csv")
    sample = tracks.sample(n=min(_SONG_SAMPLE_SIZE, len(tracks)), random_state=42)
    groups = load_sound_clusters()
    coordinates = PCA(n_components=2, random_state=42).fit_transform(groups.scaled(sample))
    return pd.DataFrame(
        {
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
            "title": sample["name"].astype(str).to_numpy(),
            "group": groups.predict(sample),
        }
    )


st.title("The data behind the recommendations", icon=":material/account_tree:")
st.caption(
    "Explore the Spotify catalogue, its audio features, and the steps that turn "
    "track data into similar-song suggestions."
)

try:
    tracks = load_analysis_dataset("data.csv")
    artist_genres = load_analysis_dataset("data_w_genres.csv")
    artist_summary = load_analysis_dataset("data_by_artist.csv")
    genre_data = load_analysis_dataset("data_by_genres.csv")
    year_data = load_analysis_dataset("data_by_year.csv")
except FileNotFoundError as error:
    st.error(str(error), icon=":material/error:")
    st.info("Download the required CSV files into `src/data/` as described in the README.")
    st.stop()

metric_columns = st.columns(3)
metric_columns[0].metric("Tracks", f"{len(tracks):,}", border=True)
metric_columns[1].metric(
    "Release years",
    f"{int(tracks['year'].min())}–{int(tracks['year'].max())}",
    border=True,
)
metric_columns[2].metric("Track fields", str(len(tracks.columns)), border=True)

st.header("Data processing workflow")
st.markdown(
    "The notebook explores the catalogue and its aggregates. The recommender "
    "then prepares a feature matrix and searches for close tracks."
)
st.mermaid_chart(
    """
    flowchart LR
        A["Spotify CSV datasets"] --> B["Clean track IDs and parse artists"]
        B --> C["Derive duration and decade"]
        C --> D["Impute and standardize numeric features"]
        D --> E["One-hot encode key and mode"]
        E --> F["Cosine nearest-neighbor index"]
        F --> G["Rank similar tracks"]
        B --> H["Explore year, decade and genre aggregates"]
        H --> I["K-means sound groups"]
        I --> J["t-SNE genre map and PCA track map"]
    """,
    alt="Workflow from Spotify CSVs through feature preparation to nearest-neighbor recommendations and exploratory cluster diagrams",
)

st.header("Source datasets")
dataset_summary = pd.DataFrame(
    [
        {
            "Dataset": "Track catalogue",
            "File": "data.csv",
            "Rows": len(tracks),
            "Purpose": "Track metadata and audio features",
        },
        {
            "Dataset": "Artist genres",
            "File": "data_w_genres.csv",
            "Rows": len(artist_genres),
            "Purpose": "Artist-level genre labels",
        },
        {
            "Dataset": "Artist summary",
            "File": "data_by_artist.csv",
            "Rows": len(artist_summary),
            "Purpose": "Audio-feature averages by artist",
        },
        {
            "Dataset": "Genre summary",
            "File": "data_by_genres.csv",
            "Rows": len(genre_data),
            "Purpose": "Audio-feature averages by genre",
        },
        {
            "Dataset": "Year summary",
            "File": "data_by_year.csv",
            "Rows": len(year_data),
            "Purpose": "Audio-feature averages by release year",
        },
    ]
)
st.dataframe(
    dataset_summary,
    hide_index=True,
    alt="The five Spotify source files, row counts, and their roles in the project",
)

st.subheader("What the model uses")
feature_groups = pd.DataFrame(
    [
        {
            "Feature group": "Audio characteristics",
            "Examples": "Energy, danceability, tempo, valence",
            "Role": "Standardized numeric similarity features",
        },
        {
            "Feature group": "Track context",
            "Examples": "Duration and explicit flag",
            "Role": "Imputed and standardized numeric features",
        },
        {
            "Feature group": "Musical labels",
            "Examples": "Key and mode",
            "Role": "One-hot encoded categorical features",
        },
        {
            "Feature group": "Track identity",
            "Examples": "Title, artist, year, popularity and genre",
            "Role": "Display and evaluation only; not used in distance",
        },
    ]
)
st.dataframe(
    feature_groups,
    hide_index=True,
    alt="Feature groups and how each participates in model recommendations",
)
st.caption(
    "The catalogue has no listener ratings or listening histories, so recommendations "
    "are content-based. The My taste page personalizes them using songs the user picks."
)

st.header("Catalogue diagrams")
decades = (
    (tracks["year"].astype(int) // 10 * 10)
    .astype(str)
    .add("s")
    .value_counts()
    .sort_index()
    .rename_axis("decade")
    .reset_index(name="tracks")
)
st.bar_chart(
    decades,
    x="decade",
    y="tracks",
    alt="Track counts by decade, showing the distribution of recordings across the catalogue",
)

st.subheader("Audio features over time")
st.line_chart(
    year_data,
    x="year",
    y=_SOUND_FEATURES,
    alt="Average acousticness, danceability, energy, instrumentalness, liveness, and valence by year",
)

st.subheader("Audio profile of the most popular genres")
top_genres = genre_data.nlargest(10, "popularity")
st.bar_chart(
    top_genres,
    x="genres",
    y=_GENRE_FEATURES,
    alt="Average valence, energy, danceability, and acousticness for the ten most popular genres",
)

st.header("What goes with popularity")
st.caption(
    "Popularity is Spotify's 0–100 score, based mostly on recent plays. These charts "
    "show association, not cause."
)

st.subheader("How popularity is spread")
zero_share = (tracks["popularity"] == 0).mean()
st.plotly_chart(
    px.bar(
        popularity_histogram(tracks),
        x="popularity",
        y="songs",
        labels={"popularity": "Popularity", "songs": "Songs"},
        color_discrete_sequence=[_GREEN],
    ),
    key="popularity_histogram",
)
st.caption(
    f"{zero_share:.0%} of songs score exactly 0, mostly recordings from before 1950. "
    f"Only {(tracks['popularity'] >= 75).mean():.1%} score 75 or more."
)

st.subheader("Popularity by decade and explicit lyrics")
decade_column, explicit_column = st.columns(2)
with decade_column:
    decade_labels = (tracks["year"].astype(int) // 10 * 10).astype(str) + "s"
    st.plotly_chart(
        box_figure(box_summary(tracks, decade_labels), "Decade"),
        key="popularity_by_decade",
    )
with explicit_column:
    explicit = tracks["explicit"].map({0: "Not explicit", 1: "Explicit"})
    recent = tracks["year"] >= 2010
    explicit_boxes = pd.concat(
        [
            box_summary(tracks, explicit).assign(period="All years"),
            box_summary(tracks[recent], explicit[recent]).assign(period="2010–2020"),
        ]
    )
    st.plotly_chart(
        box_figure(explicit_boxes, "Lyrics", color="period"),
        key="popularity_by_explicit",
    )
st.caption(
    "Boxes show the middle half of songs, the line is the median and whiskers reach "
    "1.5 box-heights (outliers are not drawn). Explicit songs look much more popular "
    "overall mainly because most are recent; since 2010 the gap is small."
)

st.subheader("Sound against popularity")
feature = st.selectbox(
    "Characteristic",
    _POPULARITY_FEATURES,
    format_func=str.capitalize,
    key="popularity_scatter_feature",
)
sample = scatter_sample(tracks, _SCATTER_SAMPLE_SIZE)
st.plotly_chart(
    px.scatter(
        sample,
        x=feature,
        y="popularity",
        color="year",
        opacity=0.6,
        hover_name="name",
        hover_data={"decade": False},
        labels={feature: feature.capitalize(), "popularity": "Popularity", "year": "Year"},
        color_continuous_scale=["#8C6CFF", "#22B8CF", "#F5D90A"],
    ).update_traces(marker_size=4),
    key="popularity_scatter",
)
st.caption(
    f"A fixed random sample of {len(sample):,} songs. Colours show that much of the "
    "pattern comes from the release year."
)

st.subheader("Correlation with popularity")
correlations = feature_correlations(tracks, _POPULARITY_FEATURES)
correlations["feature"] = correlations["feature"].str.capitalize()
st.dataframe(
    correlations.rename(
        columns={"feature": "Feature", "all songs": "All songs", "same year": "Same year"}
    ).sort_values("All songs", key=abs, ascending=False),
    hide_index=True,
    column_config={
        name: st.column_config.NumberColumn(format="%+.2f")
        for name in ("All songs", "Same year")
    },
)
st.caption(
    "Pearson correlation, from −1 to +1. \"Same year\" compares songs only with others "
    "released in the same year. Most links nearly vanish there: newer songs are "
    "louder, more energetic and less acoustic, and newer songs are also played more "
    "today. Release year, artist and genre matter far more than sound."
)

st.header("Songs grouped by sound")
st.caption(
    f"K-means splits the catalogue into {_SOUND_GROUPS} groups using audio features "
    "only (no year, popularity, key, mode or genre). Each group is named after what "
    "stands out in its average song. The groups overlap a lot (silhouette about 0.2), "
    "so read them as rough groups, not clear-cut types."
)
sound_groups = load_sound_clusters()
st.dataframe(
    sound_groups.profile(tracks),
    hide_index=True,
    column_config={
        "Share": st.column_config.NumberColumn(format="percent"),
        "Median year": st.column_config.NumberColumn(format="%d"),
        "Average popularity": st.column_config.NumberColumn(format="%.0f"),
    },
)
st.caption(
    "\"Live-sounding\" uses Spotify's estimate of an audience being present, so it "
    "includes some studio songs. \"Spoken word\" holds mostly old spoken recordings and "
    "some rap. Popularity differs between groups mainly because their eras differ."
)
group_colours = dict(
    zip(sound_groups.names_, ["#1ED760", "#7B61FF", "#FF6B6B", "#22B8CF", "#F5D90A", "#FF9F43"])
)


def group_map(frame: pd.DataFrame, axis: str, hover: str) -> None:
    figure = px.scatter(
        frame,
        x="x",
        y="y",
        color="group",
        hover_name=hover,
        opacity=0.6,
        category_orders={"group": sound_groups.names_},
        color_discrete_map=group_colours,
        labels={"x": f"{axis} 1", "y": f"{axis} 2", "group": "Sound group"},
    ).update_traces(marker_size=4)
    st.plotly_chart(figure, key=f"sound_map_{axis}")


st.subheader("Genres (t-SNE)")
st.caption(
    "Each point is a genre's average song, coloured by the closest sound group. "
    "Nearby points sound alike; the axes themselves have no meaning."
)
with st.spinner("Building the genre projection..."):
    group_map(build_genre_projection(), "t-SNE", "genre")

st.subheader("Songs (PCA)")
st.caption(
    f"A fixed sample of {_SONG_SAMPLE_SIZE:,} songs on the two main directions of "
    "the audio features, coloured by sound group."
)
with st.spinner("Building the track projection..."):
    group_map(build_song_projection(), "PCA", "title")
