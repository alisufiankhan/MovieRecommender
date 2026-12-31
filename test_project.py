"""Run with python test_project.py, python -m unittest or pytest."""

import csv
import unittest
from io import StringIO

from data import MovieData, parse_names, readable_genres
from recommender import Recommender


def csv_file(header, rows):
    """Build a small CSV in memory, including quoted JSON fields."""
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    stream.seek(0)
    return stream


def load_sample(movies, credits=()):
    return MovieData(
        csv_file(["id", "title", "release_date", "genres", "keywords", "overview"], movies),
        csv_file(["movie_id", "cast"], credits),
    )


class PipelineTests(unittest.TestCase):
    def test_malformed_fields(self):
        for field in (None, "", "bad JSON", "null", "{}", "[null, 4, {}, false]"):
            with self.subTest(field=field):
                self.assertEqual(parse_names(field), [])
                self.assertEqual(readable_genres(field), "")

    def test_first_three_valid_names(self):
        cast = ('[{"name": 3}, {"name": "..."}, {"name": "Tom Hanks"},'
                ' {"name": null}, {"name": "Hernández"}, {"name": "Юлия Снигирь"},'
                ' {"name": "Fourth Actor"}]')
        self.assertEqual(parse_names(cast, limit=3), ["tomhanks", "hernández", "юлияснигирь"])
        self.assertEqual(parse_names('[{"name": "Γη"}, {"name": "超级妈妈"}]'), ["γη", "超级妈妈"])

    def test_merge_and_missing_overview(self):
        movies = [
            [1, "One", "2001-01-01", "[]", "[]", " A   BRAVE hero "],
            [2, "Two", "2002-01-01", '[{"name":"Science Fiction"},{"name":"Drama"}]',
             '[{"name":"Time Travel"}]', ""],
        ]
        # Reverse the order so a join by row position would fail.
        credits = [[2, '[{"name":"Tom Hanks"}]'], [1, '[{"name":"Alice"}]']]
        df = load_sample(movies, credits).df
        self.assertEqual(list(df["label"]), ["One (2001)", "Two (2002)"])
        self.assertEqual(df.at[0, "tags"], "a brave hero alice")
        self.assertEqual(df.at[1, "tags"], "sciencefiction drama timetravel tomhanks")
        self.assertEqual(df.at[1, "genres_readable"], "Science Fiction, Drama")

    def test_missing_credits_and_invalid_dates(self):
        data = load_sample([[7, " NA ", "2001-02-30", "", "invalid", "Flying"]],
                           [[8, '[{"name":"Wrong Actor"}]']])
        self.assertEqual(data.missing_credits, 1)
        self.assertEqual(data.df.at[0, "label"], "NA (Unknown year)")
        self.assertEqual(data.df.at[0, "tags"], "flying")

    def test_filter_and_disambiguate_labels(self):
        df = load_sample([
            [1, "Same", "", "", "", "First story"],
            [2, "Empty", "", "bad", "[]", " ... "],
            [3, "Same", "", "", "", "Another story"],
            [4, "  ", "", "", "", "No title"],
        ]).df
        self.assertEqual(list(df.index), [0, 1])
        self.assertEqual(list(df["label"]), ["Same (Unknown year) [1]", "Same (Unknown year) [3]"])

    def test_invalid_and_duplicate_ids(self):
        movie = [1, "One", "", "", "", "Hero"]
        with self.assertRaisesRegex(ValueError, "Duplicate id"):
            load_sample([movie, movie])
        with self.assertRaisesRegex(ValueError, "Duplicate movie_id"):
            load_sample([movie], [[1, "[]"], [1, "[]"]])
        for key in ("", "bad", "1.5"):
            with self.assertRaisesRegex(ValueError, "invalid id"):
                load_sample([[key, *movie[1:]]])

    def test_no_usable_movies(self):
        for rows in ([], [[1, "Empty", "", "[]", "[]", ""]]):
            with self.assertRaisesRegex(ValueError, "No movies"):
                load_sample(rows)


class ProjectTests(unittest.TestCase):
    """Run the entire pipeline and model once for the bundled dataset."""

    @classmethod
    def setUpClass(cls):
        cls.data = MovieData()
        cls.model = Recommender(cls.data.df)
        cls.label = "Avatar (2009)"

    def test_bundled_data(self):
        df = self.data.df
        self.assertEqual(len(df), 4803)
        self.assertEqual(self.data.missing_credits, 0)
        self.assertTrue(df["id"].is_unique and df["label"].is_unique)
        self.assertTrue(df["tags"].str.strip().ne("").all())
        self.assertTrue(df["cast_list"].str.len().le(3).all())
        self.assertIn(self.label, set(df["label"]))
        self.assertTrue((self.model.similarity.diagonal() > 0).all())

    def test_selected_movie_not_in_results(self):
        results = self.model.recommend(self.label)
        self.assertNotIn(("Avatar", "2009"), zip(results["title"], results["year"]))

    def test_result_count_equals_n(self):
        for n in (5, 10, 20):
            self.assertEqual(len(self.model.recommend(self.label, n=n)), n)

    def test_scores_descending(self):
        results = self.model.recommend(self.label)
        self.assertTrue(results["score"].is_monotonic_decreasing)

    def test_unknown_label_raises(self):
        with self.assertRaises(ValueError):
            self.model.recommend("This Movie Does Not Exist (1800)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
