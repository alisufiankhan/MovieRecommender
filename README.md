# Movie Recommender (Content-Based)

A content-based movie recommendation system built for **COMP-212L (Programming for AI Lab)**.
You pick a movie you liked and it shows you the most similar movies, based only on
each film's own attributes (genres, keywords, cast, and overview). There is no login,
no database, no ratings history, and no external API.

## Group

| Member | Roll / Reg # | Role |
| --- | --- | --- |
| Ali Sufian (Lead) | B25F0559AI154 | Backend / Interface / Algorithm |
| Muneeb Gulistan | B25F0326AI153 | Data / Pipeline |

## What it does

1. Loads the TMDB 5000 movie dataset (two CSV files).
2. Cleans and merges each movie's genres, keywords, cast, and overview into a
   single text field called **tags**.
3. Converts the tags into number vectors using **TF-IDF**.
4. Measures how close any two movies are using **cosine similarity**.
5. Shows the top-N most similar movies for the film you choose, in a simple
   Streamlit web page with a table and a bar chart.

## Setup

You need **Python 3.10 or newer**.

1. (Recommended) create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate      # on Windows
   source venv/bin/activate   # on macOS / Linux
   ```

2. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Make sure the data files are present:

   ```
   data/tmdb_5000_movies.csv
   data/tmdb_5000_credits.csv
   ```

## Run

Start the web app:

```bash
streamlit run app.py
```

Inspect the data before building the model. This prints coverage counts and the
tags for the first movie.

```bash
python data.py
```

Run the pipeline and recommendation tests with the bundled CSV files.

```bash
python test_project.py
```

## Files

| File | What it contains |
| --- | --- |
| `data/tmdb_5000_movies.csv` | Movie metadata (genres, keywords, overview, ...) |
| `data/tmdb_5000_credits.csv` | Cast and crew for each movie |
| `data.py` | Loads, validates and joins the data, builds tags and prints a quality report |
| `recommender.py` | `Recommender` class: TF-IDF + cosine similarity |
| `app.py` | Streamlit interface (one page) |
| `test_project.py` | Small CSV examples and full-dataset checks using Python's unittest |
| `requirements.txt` | The five libraries this project uses |
| `README.md` | This file |
| `VIVA_NOTES.md` | Plain explanations and likely viva questions |
| `.gitignore` | Ignores cache and virtual-environment folders |

## How it works

- **Data (`data.py`).** pandas reads only the required columns and checks that each
  file has unique integer IDs. A left join matches `movies.id` to `credits.movie_id`,
  preserving films that lack credits. The pipeline parses JSON with `json.loads`,
  skips invalid names, and combines the overview, genres, keywords and first three
  valid cast names into lowercase **tags**. Names retain Unicode letters and digits,
  so "Tom Hanks" becomes "tomhanks" and "Hernández" becomes "hernández". Rows without
  a title or any letters or digits in the tags are dropped. A readable genre string
  and a **label** such as "Avatar (2009)" are also built. Missing or invalid dates
  show "Unknown year". Identical labels get a movie ID suffix.

- **Algorithm (`recommender.py`).** `TfidfVectorizer(max_features=5000, stop_words="english")`
  turns the tags into vectors, giving more weight to words that are rare across the
  whole dataset. The vectors are stored as float32 to save memory, and one
  `cosine_similarity` matrix is built. For a chosen movie, every other movie is
  ranked by its cosine-similarity score and the top-N are returned (the chosen movie
  itself is always excluded).

- **Interface (`app.py`).** Streamlit shows a searchable dropdown, a slider for the
  number of recommendations, and a **Recommend** button. The results appear as a
  ranked table (with similarity to 3 decimals) and a horizontal bar chart. The data
  and model are built once and cached with `st.cache_resource`.

## Bundled data check

Both CSVs contain 4,803 rows. Every movie has a matching credits row, and all
4,803 films have unique labels and usable tags. Some fields are still empty.

| Missing or empty after cleaning | Movies |
| --- | ---: |
| Overview | 4 |
| Release year | 1 |
| Genres | 28 |
| Keywords | 412 |
| Cast | 43 |

These counts overlap. For example, *Food Chains (2014)* has no overview, but
its genre supplies the tag `documentary`. Run `python data.py` to recompute the counts.

## Limitations

- **Content-based only.** It only compares a movie to other movies by their own
  attributes. It does not learn from user ratings or from what other people liked,
  so it cannot discover tastes outside the chosen movie's own features.
- **Cold tags.** A movie with a very short overview and few genres/keywords has weak
  tags, so its recommendations are less reliable.
- **Fixed dataset.** It only knows the roughly 4,800 movies in the TMDB 5000 files;
  newer or missing films cannot be recommended.
- **Words, not meaning.** TF-IDF matches words, not their meaning, so two movies that
  use different words for the same idea may look less similar than they really are.
- **No posters, no deployment.** This is a local teaching project; it shows text and
  a simple chart only.
