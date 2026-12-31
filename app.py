"""
app.py
A one-page Streamlit app. The user picks a movie and gets similar ones,
shown as a table and a bar chart.

Run with:  streamlit run app.py

Course:  COMP-212L (Programming for AI Lab)
Member:  Ali Sufian  -  Backend / Interface
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from data import CREDITS_CSV, MOVIES_CSV, MovieData
from recommender import Recommender

# Page setup (title shown on the browser tab + centered content).
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

# A little styling so the page looks clean. A dim slate background with a
# single warm accent colour. (The core project runs fine without this; it
# is purely for presentation.)
ACCENT = "#e0a458"   # warm amber accent used across the page

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp { background: #1b222c; }   /* dim slate, not harsh black */

    .hero {
        background: #242d39;
        border: 1px solid rgba(255,255,255,0.06);
        border-left: 4px solid #e0a458;
        padding: 1.8rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.6rem;
    }
    .hero h1 { color: #f2f4f7; font-weight: 700; font-size: 2.3rem; margin: 0; letter-spacing: -0.5px; }
    .hero p  { color: #9aa3b2; font-size: 1.02rem; margin: 0.45rem 0 0; }

    .stButton > button {
        background: #e0a458; color: #1b222c; border: none; border-radius: 10px;
        padding: 0.55rem 1.7rem; font-weight: 600; font-size: 0.98rem;
        transition: background .15s ease, transform .15s ease;
    }
    .stButton > button:hover { background: #ecbe80; color: #1b222c; transform: translateY(-1px); }

    [data-testid="stMetric"] {
        background: #242d39;
        border: 1px solid rgba(255,255,255,0.06);
        padding: 1rem 1.1rem; border-radius: 12px;
    }
    [data-testid="stMetricValue"] { color: #e0a458; font-weight: 700; }

    .section-title {
        font-weight: 600; font-size: 1.15rem;
        margin: 1.6rem 0 0.55rem; color: #e8eaed;
    }
    .footer {
        text-align: center; color: #6b7482;
        font-size: 0.85rem; margin-top: 2.5rem; padding-top: 1rem;
        border-top: 1px solid rgba(255,255,255,0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    """Load the data and build the recommender once, then reuse it.

    st.cache_resource makes Streamlit keep this heavy object in memory,
    so the model is not rebuilt every time the page updates.
    """
    data = MovieData()
    if len(data.df) < 2:
        raise ValueError("At least two usable movies are needed for recommendations.")
    return Recommender(data.df)


# Stop early with a clear message if a data file is missing.
for path in (MOVIES_CSV, CREDITS_CSV):
    if not path.is_file():
        st.error(
            f"Missing data file: {path}\n\n"
            "Please put the TMDB CSV files inside the 'data' folder next to "
            "app.py:\n\n"
            "- data/tmdb_5000_movies.csv\n"
            "- data/tmdb_5000_credits.csv"
        )
        st.stop()

try:
    recommender = load_model()
except ValueError as error:
    st.error(f"Could not prepare the movie data. {error}")
    st.stop()
labels = sorted(recommender.df["label"])  # all movie labels, A to Z

# 1 + 2. Title and one-line description (inside a clean header panel).
st.markdown(
    """
    <div class="hero">
        <h1>🎬 Movie Recommender</h1>
        <p>Pick a movie you liked and get similar ones.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 3. Searchable dropdown with nothing selected at the start.
selected = st.selectbox(
    "Choose a movie",
    labels,
    index=None,
    placeholder="Type to search for a movie...",
)

# 4. How many recommendations to show.
n = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)

# 5. The Recommend button.
if st.button("Recommend"):
    if selected is None:
        st.warning("Please select a movie first.")
    else:
        results = recommender.recommend(selected, n=n)

        # Small summary cards above the results.
        top = results.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Top match", top["title"])
        c2.metric("Best similarity", f"{top['score']:.3f}")
        c3.metric("Shown", len(results))

        # 6. Results table: Rank, Title, Year, Genres, Similarity (3 decimals).
        st.markdown('<div class="section-title">Your recommendations</div>',
                    unsafe_allow_html=True)
        table = results.copy()
        table.insert(0, "Rank", range(1, len(table) + 1))
        table = table.rename(columns={
            "title": "Title",
            "year": "Year",
            "genres": "Genres",
            "score": "Similarity",
        })
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Rank": st.column_config.NumberColumn("Rank", width="small"),
                "Similarity": st.column_config.ProgressColumn(
                    "Similarity",
                    format="%.3f",
                    min_value=0.0,
                    max_value=float(table["Similarity"].max()),
                ),
            },
        )

        # 7. Horizontal bar chart with the highest score at the top.
        st.markdown('<div class="section-title">Similarity chart</div>',
                    unsafe_allow_html=True)
        titles = list(results["title"])[::-1]    # reverse so the best is on top
        scores = list(results["score"])[::-1]

        fig, ax = plt.subplots(figsize=(7, 4.2))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")

        # One accent colour, fading in for a clean (non-rainbow) look.
        rgb = (224 / 255, 164 / 255, 88 / 255)   # the amber accent
        alphas = np.linspace(0.45, 1.0, len(scores))
        colors = [(rgb[0], rgb[1], rgb[2], a) for a in alphas]
        bars = ax.barh(titles, scores, color=colors, edgecolor="none")

        # Write the score at the end of each bar.
        for bar, score in zip(bars, scores):
            ax.text(bar.get_width() + 0.004,
                    bar.get_y() + bar.get_height() / 2,
                    f"{score:.3f}", va="center", ha="left",
                    color="#9aa3b2", fontsize=8)

        ax.set_xlabel("Similarity", color="#9aa3b2")
        ax.set_title("Similarity scores", color="#e8eaed", fontweight="bold")
        ax.tick_params(colors="#9aa3b2")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.margins(x=0.14)

        st.pyplot(fig)

# A small footer with the project details.
st.markdown(
    """
    <div class="footer">
        COMP-212L · Content-Based Movie Recommender<br>
        Ali Sufian · Muneeb Gulistan
    </div>
    """,
    unsafe_allow_html=True,
)
