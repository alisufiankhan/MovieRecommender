# Viva Notes — Movie Recommender (Content-Based)

These notes explain the project in plain words so each member can explain their part
line by line. The work is split into three parts:

- **Part 1 — Data (Muneeb Gulistan)**
- **Part 2 — Algorithm (Ali Sufian)**
- **Part 3 — Interface (Ali Sufian)**

---

## The three big ideas (read this first)

**Tags.** For each movie we build one short piece of text called *tags*. It is made of
the overview words plus the genres, keywords, and top cast, all in lowercase. The idea
is simple: if we describe every movie with the same kind of text, we can compare movies
by comparing their text. Example tags for a film might be:
`"a hero saves the city action adventure superhero christianbale ..."`.

**TF-IDF (Term Frequency – Inverse Document Frequency).** This turns the tags text into
numbers. Each movie becomes a vector (a list of numbers), one number per word.

- *Term Frequency*: a word that appears more in a movie's tags gets a higher number.
- *Inverse Document Frequency*: a word that appears in almost every movie (like "man"
  or "life") gets a smaller weight, because it does not help tell movies apart.

So TF-IDF gives **big weights to words that are important and rare**, and small weights
to common words. We also drop English stop words ("the", "and", ...) and keep only the
5000 most useful words.

**Cosine similarity.** Once every movie is a vector, we measure how similar two movies
are by the **angle** between their vectors, not their length. The score is between 0 and
1: `1` means the two tag-vectors point the same way (very similar), `0` means they share
nothing. We compute this for every pair of movies and store it in one big matrix, so
looking up "which movies are closest to movie X" is just reading one row and sorting it.

---

## Part 1 — Data (Muneeb Gulistan)

File: `data.py`

### What this part does
Loads the two CSV files, cleans the messy columns, and produces one tidy table where
every movie has a `tags` string, a readable genre string, and a display `label`.

### A short demo

Run `python data.py`. Both files contain 4,803 rows. All movies match a credits
row by ID, but 43 of those rows have no usable cast. The pipeline keeps all
4,803 films. All four movies with blank overviews still have other tags.

Use the printed example to explain how one row becomes input for Ali's model.

1. Match *Avatar* to its credits using ID `19995`. The dropdown label is `Avatar (2009)`.
2. Keep `Science Fiction` readable for the table. In the tags it becomes `sciencefiction`.
3. The first three cast tokens are `samworthington`, `zoesaldana` and `sigourneyweaver`.
4. Join the overview words, genres, keywords and cast in that order. The model
   takes this text from `df["tags"]` and turns it into numbers.

### Functions, explained

- **`_read_table(path, key, columns)`** — Reads only the columns we need. It checks
  for missing, non-numeric or duplicate IDs before joining the tables. Duplicate IDs
  could create multiple rows for a single film.

- **`clean_name(text)`** — Lowercases a name and removes every character that is not a
  letter or a number. "Tom Hanks" becomes "tomhanks". Unicode support keeps names
  like "Юлия Снигирь" as a token (`юлияснигирь`).

- **`parse_names(json_text, limit=None)`** — The genres, keywords, and cast columns are
  stored as JSON text. The helper `_names` reads the JSON with `json.loads` and
  skips invalid entries. We use `limit=3` to keep the first three valid cast names
  in the file's order. Missing or malformed JSON produces an empty list.

- **`readable_genres(json_text)`** — Like `parse_names`, but it keeps the original,
  nicely spelled names and joins them with commas ("Action, Adventure") for display.

- **`MovieData.__init__`** — Stores the two file paths and calls `_build()`, saving the
  final clean table as `self.df`.

- **`MovieData._get_year(release_date)`** — Reads the year from a valid ISO date.
  Missing or impossible dates, such as `2001-02-30`, give "Unknown year".

- **`MovieData._build()`** — The main pipeline: load both CSVs, merge on the movie id,
  skip blank titles, parse the JSON columns, combine the fields into `tags`,
  build `year` and `label`, drop unusable tags, reset the index, and add the ID to
  repeated labels. A fresh index keeps row numbers aligned with the model.

### Likely viva questions (Part 1)

1. **Why do you merge the two CSV files?**
   One file has genres, keywords and overviews. The other has cast. We join by ID
   because titles can repeat, as with *Batman* (1966 and 1989). A left join keeps a
   movie even if its credits row is missing.

2. **Why do you use `json.loads` on the genres column?**
   Those columns are stored as JSON text, not plain words. `json.loads` turns the text
   into a real Python list of dictionaries so we can read each `"name"`.

3. **Why turn "Tom Hanks" into "tomhanks"?**
   So the actor stays one single token. Otherwise TF-IDF would treat "tom" and "hanks"
   as two ordinary words and the link to that actor would be lost.

4. **How do you stop the program from crashing on bad data?**
   Missing descriptions become empty strings and bad JSON contributes no names.
   If the ID is invalid or repeated we stop with an error because we cannot
   reliably match the movie to its cast.

5. **What is a `label` and why make it unique?**
   The label is "Title (Year)" shown in the dropdown. If two movies share the same title
   and year, we add the movie id in brackets so the user (and the lookup) can tell them apart.

---

## Part 2 — Algorithm (Ali Sufian)

File: `recommender.py`

### What this part does
Turns the `tags` text into TF-IDF vectors, builds one cosine-similarity matrix, and
returns the most similar movies for any chosen title.

### Functions, explained

- **`Recommender.__init__(df)`** — Takes the clean table. It (1) builds the TF-IDF
  vectors with `TfidfVectorizer(max_features=5000, stop_words="english")`, (2) converts
  them to float32 and builds the `cosine_similarity` matrix, and (3) stores a dictionary
  that maps each label to its row number for fast lookup.

- **`Recommender.recommend(label, n=10)`** — Looks up the row for the chosen label
  (raising `ValueError` if it is unknown), reads that movie's row of similarity scores,
  sorts all movies from most to least similar, skips the chosen movie itself, and returns
  the top `n` as a DataFrame with columns `title, year, genres, score`.

### Likely viva questions (Part 2)

6. **What does `TfidfVectorizer` actually produce?**
   A matrix where each row is a movie and each column is a word; the value is that word's
   TF-IDF weight for that movie.

7. **Why `max_features=5000` and `stop_words="english"`?**
   `max_features=5000` keeps only the 5000 most useful words to stay fast and small.
   `stop_words="english"` drops common words like "the" and "is" that do not help
   distinguish movies.

8. **Why convert the vectors to float32?**
   float32 uses half the memory of float64. With thousands of movies the similarity
   matrix is large, so this keeps memory use lower.

9. **What does cosine similarity measure, and what is its range?**
   The cosine of the angle between two movie vectors. It ranges from 0 (nothing in common)
   to 1 (pointing the same direction, very similar). It ignores vector length, so a long
   overview does not automatically look "more similar".

10. **How do you make sure the chosen movie is not in its own results?**
    We skip the row whose index equals the chosen movie's index while collecting results.

11. **What happens if someone asks for a movie that is not in the data?**
    `recommend` raises a `ValueError` with a clear message, because the label is not in
    the lookup dictionary.

---

## Part 3 — Interface (Ali Sufian)

File: `app.py`

### What this part does
Shows a one-page Streamlit app: choose a movie, pick how many results you want, press
**Recommend**, and see a ranked table plus a bar chart.

### Functions / sections, explained

- **`load_model()`** — Builds the `MovieData` and `Recommender` once. It is wrapped in
  `@st.cache_resource` so Streamlit keeps the model in memory instead of rebuilding it
  every time the page refreshes.

- **The CSV check** — Before anything else, the app checks both CSV files exist. If one
  is missing, it shows which file is missing and where to put it, then stops.

- **The widgets** — A title and one-line description, a searchable `selectbox` of all
  labels sorted A–Z (nothing selected at the start), a `slider` for 5–20 recommendations
  (default 10), and a **Recommend** button. If no movie is selected, it shows a warning.

- **The output** — A table with Rank, Title, Year, Genres, and Similarity (3 decimals,
  index hidden), and a Matplotlib horizontal bar chart with the highest score at the top.

### Likely viva questions (Part 3)

12. **Why use `st.cache_resource`?**
    Loading the data and building the similarity matrix is slow. Caching builds it once
    and reuses it, so the app stays fast when the user changes widgets.

13. **How does the dropdown start empty, and how is it searchable?**
    We pass `index=None` with a placeholder so nothing is selected at first, and Streamlit's
    `selectbox` already lets the user type to filter the list.

14. **Why reverse the data before the bar chart?**
    Matplotlib's `barh` draws from the bottom up, so we reverse the list to put the
    highest-scoring movie at the top of the chart.

15. **What happens if the user presses Recommend without choosing a movie?**
    The app checks if the selection is `None` and shows a warning instead of crashing.

---

### Quick recap for everyone
- **Data** makes the clean `tags` text.
- **Algorithm** turns tags into vectors (TF-IDF) and compares them (cosine similarity).
- **Interface** lets the user pick a movie and shows the closest matches.
