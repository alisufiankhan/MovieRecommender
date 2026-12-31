"""
app.py
A one-page Streamlit app. The user picks a movie and gets similar ones,
shown as a table and a bar chart.

Run with:  streamlit run app.py

Course:  COMP-212L (Programming for AI Lab)
Member:  Ali Sufian  -  Backend / Interface
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from data import MovieData
from recommender import Recommender

# Where the two CSV files live.
MOVIES_CSV = os.path.join("data", "tmdb_5000_movies.csv")
CREDITS_CSV = os.path.join("data", "tmdb_5000_credits.csv")

# Page setup (title shown on the browser tab + centered content).
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

# ---- Presentation styling (an editorial, cinematic look). ----
# A deep charcoal background, a refined serif display font, and one muted
# gold accent. The core project runs fine without any of this styling.
GOLD = "#c8a15a"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp { background: #101216; }           /* deep charcoal */
    .block-container { padding-top: 3.2rem; max-width: 820px; }

    /* ---- header ---- */
    .kicker {
        text-transform: uppercase; letter-spacing: 0.24em;
        font-size: 0.72rem; font-weight: 600; color: #c8a15a; margin-bottom: 0.7rem;
    }
    .display {
        font-family: 'Fraunces', serif; font-weight: 600;
        font-size: 3rem; line-height: 1.04; color: #ece7dd; margin: 0;
    }
    .subtitle { color: #8a8f99; font-size: 1.05rem; margin: 0.8rem 0 0; }
    .hairline { height: 1px; background: rgba(255,255,255,0.08); margin: 1.6rem 0 1.9rem; }

    /* ---- field labels ---- */
    .field-label {
        text-transform: uppercase; letter-spacing: 0.14em;
        font-size: 0.70rem; font-weight: 600; color: #8a8f99;
        margin: 0.4rem 0 0.35rem;
    }

    /* ---- button ---- */
    .stButton > button {
        background: #c8a15a; color: #141414; border: none; border-radius: 8px;
        padding: 0.55rem 2rem; font-weight: 600; letter-spacing: 0.02em;
        transition: background .15s ease, transform .15s ease;
    }
    .stButton > button:hover { background: #d8b674; color: #141414; transform: translateY(-1px); }

    /* ---- section heading ---- */
    .section {
        font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.35rem;
        color: #ece7dd; margin: 2rem 0 0.7rem;
    }

    /* ---- stat blocks (editorial, not cards) ---- */
    .stat { border-left: 2px solid rgba(200,161,90,0.55); padding-left: 0.9rem; }
    .stat-value {
        font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.5rem;
        color: #c8a15a; line-height: 1.15;
    }
    .stat-label {
        text-transform: uppercase; letter-spacing: 0.14em;
        font-size: 0.66rem; color: #8a8f99; margin-top: 0.3rem;
    }

    .footer {
        text-align: center; color: #5b616c; font-size: 0.82rem;
        margin-top: 3rem; padding-top: 1.1rem; border-top: 1px solid rgba(255,255,255,0.07);
        letter-spacing: 0.02em;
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
    data = MovieData(MOVIES_CSV, CREDITS_CSV)
    return Recommender(data.df)


# Stop early with a clear message if a data file is missing.
for path in (MOVIES_CSV, CREDITS_CSV):
    if not os.path.exists(path):
        st.error(
            "Missing data file: " + path + "\n\n"
            "Please put the TMDB CSV files inside the 'data' folder next to "
            "app.py:\n\n"
            "- data/tmdb_5000_movies.csv\n"
            "- data/tmdb_5000_credits.csv"
        )
        st.stop()

recommender = load_model()
labels = sorted(recommender.df["label"])  # all movie labels, A to Z

# 1 + 2. Title and one-line description (editorial header).
st.markdown(
    """
    <div class="kicker">Content-Based Movie Recommender</div>
    <h1 class="display">Movie Recommender</h1>
    <p class="subtitle">Pick a movie you liked and get similar ones.</p>
    <div class="hairline"></div>
    """,
    unsafe_allow_html=True,
)

# 3. Searchable dropdown with nothing selected at the start.
st.markdown('<div class="field-label">Choose a movie</div>', unsafe_allow_html=True)
selected = st.selectbox(
    "Choose a movie",
    labels,
    index=None,
    placeholder="Type to search for a movie...",
    label_visibility="collapsed",
)

# 4. How many recommendations to show.
st.markdown('<div class="field-label">Number of recommendations</div>', unsafe_allow_html=True)
n = st.slider("Number of recommendations", min_value=5, max_value=20, value=10,
              label_visibility="collapsed")

st.write("")

# 5. The Recommend button.
if st.button("Recommend"):
    if selected is None:
        st.warning("Please select a movie first.")
    else:
        results = recommender.recommend(selected, n=n)

        # Editorial summary line (three stats, no cards).
        top = results.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="stat"><div class="stat-value">{top["title"]}</div>'
                    f'<div class="stat-label">Top match</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="stat"><div class="stat-value">{top["score"]:.3f}</div>'
                    f'<div class="stat-label">Best similarity</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="stat"><div class="stat-value">{len(results)}</div>'
                    f'<div class="stat-label">Recommendations</div></div>', unsafe_allow_html=True)

        # 6. Results table: Rank, Title, Year, Genres, Similarity (3 decimals).
        st.markdown('<div class="section">Recommendations</div>', unsafe_allow_html=True)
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
            use_container_width=True,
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
        st.markdown('<div class="section">Similarity chart</div>', unsafe_allow_html=True)
        titles = list(results["title"])[::-1]    # reverse so the best is on top
        scores = list(results["score"])[::-1]

        fig, ax = plt.subplots(figsize=(7, 4.3))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")

        # One gold accent, fading in gently down the ranks (clean, not rainbow).
        rgb = (200 / 255, 161 / 255, 90 / 255)
        alphas = np.linspace(0.40, 1.0, len(scores))
        colors = [(rgb[0], rgb[1], rgb[2], a) for a in alphas]
        bars = ax.barh(titles, scores, color=colors, height=0.62, edgecolor="none")

        # Write the score at the end of each bar.
        for bar, score in zip(bars, scores):
            ax.text(bar.get_width() + 0.004,
                    bar.get_y() + bar.get_height() / 2,
                    f"{score:.3f}", va="center", ha="left",
                    color="#8a8f99", fontsize=8)

        ax.set_xlabel("Similarity", color="#8a8f99", fontsize=9)
        ax.tick_params(colors="#8a8f99", labelsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.margins(x=0.16)

        st.pyplot(fig)

# A small footer with the project details.
st.markdown(
    """
    <div class="footer">
        COMP-212L &nbsp;·&nbsp; Content-Based Movie Recommender &nbsp;·&nbsp;
        Ali Sufian &amp; Muneeb Gulistan
    </div>
    """,
    unsafe_allow_html=True,
)
