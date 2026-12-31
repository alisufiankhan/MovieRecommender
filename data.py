"""
data.py
Loads and cleans the TMDB movie data, then builds one tidy DataFrame
that the recommender can use.

Course:  COMP-212L (Programming for AI Lab)
Member:  Muneeb Gulistan  -  Data / Pipeline
"""

import json
import unicodedata
from datetime import date
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
MOVIES_CSV = DATA_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV = DATA_DIR / "tmdb_5000_credits.csv"


def clean_name(text):
    """Lowercase a name and keep only letters and numbers.

    Example: "Tom Hanks" becomes "tomhanks".
    This keeps a person or tag as a single word so TF-IDF treats it
    as one token instead of several common words.
    """
    # Preserve letters in names such as Hernández and Юлия Снигирь.
    text = unicodedata.normalize("NFC", text.lower())
    return "".join(char for char in text if char.isalnum())


def _names(json_text):
    """Read usable names in source order, keeping their display spelling."""
    try:
        items = json.loads(json_text)
    except (TypeError, ValueError):
        return []

    if not isinstance(items, list):
        return []

    names = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("name")
            if isinstance(name, str) and any(char.isalnum() for char in name):
                names.append(name.strip())
    return names


def parse_names(json_text, limit=None):
    """Return cleaned tokens, counting only valid names towards the limit."""
    return [clean_name(name) for name in _names(json_text)[:limit]]


def readable_genres(json_text):
    """Return genres as a human-readable string, e.g. "Action, Adventure".

    This keeps the original spacing and capitalization for display,
    unlike the cleaned names used for the tags.
    """
    return ", ".join(_names(json_text))


def _read_table(path, key, columns):
    """Read only the fields we use and reject ambiguous movie IDs."""
    table = pd.read_csv(path, usecols=[key, *columns], dtype=str, keep_default_na=False)
    ids = table[key].str.strip()
    if not ids.str.fullmatch(r"[0-9]+").all():
        raise ValueError(f"Missing or invalid {key} in {path}. Expected integer IDs.")
    table[key] = ids.astype("int64")
    duplicate = table[key].duplicated()
    if duplicate.any():
        example = table.loc[duplicate, key].iloc[0]
        raise ValueError(f"Duplicate {key} {example} in {path}. Expected one row per movie.")
    return table


class MovieData:
    """Loads the two CSV files and builds one clean DataFrame.

    After creating the object, the cleaned table is available as `self.df`.
    """

    def __init__(self, movies_path=MOVIES_CSV, credits_path=CREDITS_CSV):
        self.movies_path = movies_path
        self.credits_path = credits_path
        self.df = self._build()

    def _get_year(self, release_date):
        """Return the 4-digit year as text, or "Unknown year" if missing."""
        try:
            return f"{date.fromisoformat(release_date).year:04d}"
        except (TypeError, ValueError):
            return "Unknown year"

    def _build(self):
        # 1. Skip unused columns such as crew when reading the large CSVs.
        movies = _read_table(self.movies_path, "id",
                             ["title", "release_date", "genres", "keywords", "overview"])
        credits = _read_table(self.credits_path, "movie_id", ["cast"])
        self.movie_count = len(movies)
        self.credit_count = len(credits)

        # 2. A film can still be recommended even if its credits are missing.
        credits = credits.rename(columns={"movie_id": "id"})
        df = movies.merge(credits, on="id", how="left", validate="one_to_one")
        self.missing_credits = int(df["cast"].isna().sum())
        df["cast"] = df["cast"].fillna("")

        # 3. Avoid blank dropdown entries. Keep literal titles such as "NA".
        df["title"] = df["title"].str.strip()
        df = df[df["title"] != ""].copy()

        # 4. Parse the JSON columns into lists of cleaned names.
        df["genre_list"] = df["genres"].apply(parse_names)            # all genres
        df["keyword_list"] = df["keywords"].apply(parse_names)        # all keywords
        df["cast_list"] = df["cast"].apply(lambda t: parse_names(t, limit=3))  # first 3 cast

        # Keep a separate readable genre column just for display.
        df["genres_readable"] = df["genres"].apply(readable_genres)

        # 5. keep_default_na=False reads empty overview cells as empty strings.
        df["overview"] = df["overview"].str.strip()

        # 6. Build the tags string: overview words + genres + keywords + cast.
        #    Everything is lowercase and joined into one string per movie.
        df["tags"] = [
            " ".join(overview.lower().split() + genres + keywords + cast)
            for overview, genres, keywords, cast in zip(
                df["overview"], df["genre_list"], df["keyword_list"], df["cast_list"]
            )
        ]

        # 7. Build a display label: "Title (Year)".
        df["year"] = df["release_date"].apply(self._get_year)
        df["label"] = df["title"].astype(str) + " (" + df["year"] + ")"

        # 8. Drop rows whose tags ended up empty, then reset the index.
        has_tags = df["tags"].map(lambda text: any(c.isalnum() for c in text))
        df = df.loc[has_tags].reset_index(drop=True)
        if df.empty:
            raise ValueError("No movies with a title and usable tags were found.")

        # 9. If two movies share the same label, add the id to tell them apart.
        same = df["label"].duplicated(keep=False)
        df.loc[same, "label"] = (df.loc[same, "label"]
                                 + " [" + df.loc[same, "id"].astype(str) + "]")

        return df

    def print_report(self):
        """Show coverage and one example without training the recommender."""
        df = self.df
        print(f"Movie rows: {self.movie_count:,}   Credit rows: {self.credit_count:,}")
        print(f"Movies without a matching credit row: {self.missing_credits:,}")
        print(f"Dropped for missing title or tags: {self.movie_count - len(df):,}")
        print(f"Ready for TF-IDF: {len(df):,} movies, {df['label'].nunique():,} unique labels")
        print("Missing fields among retained movies")
        print(f"  Overview: {(df['overview'] == '').sum()}")
        print(f"  Year: {(df['year'] == 'Unknown year').sum()}")
        for field, label in [("genre_list", "Genres"), ("keyword_list", "Keywords"),
                             ("cast_list", "Cast")]:
            print(f"  {label}: {(df[field].str.len() == 0).sum()}")

        example = df.iloc[0]
        print(f"\nExample: {example['label']} (ID {example['id']})")
        print("Genres:", example["genres_readable"])
        print("Cast tokens:", ", ".join(example["cast_list"]))
        print("Tags:", example["tags"])


if __name__ == "__main__":
    MovieData().print_report()
