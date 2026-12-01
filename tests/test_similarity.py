import unittest

import numpy as np

from dejavu.data import clean
from dejavu.evaluate import baseline_matrix, scores, weighted_hybrid
from dejavu.features import segments


class SimilarityTests(unittest.TestCase):
    def test_candidate_swap_flips_margin(self):
        row = {"anchor_text": "anchor", "text_a": "a", "text_b": "bb"}
        swapped = dict(row, text_a="bb", text_b="a")
        margins = baseline_matrix([row, swapped], lambda a, b: np.array([len(b)]))
        np.testing.assert_array_equal(margins.ravel(), [1, -1])
        self.assertEqual(scores(margins.ravel(), [True, False])["accuracy"], 1)

    def test_ties(self):
        self.assertEqual(scores(np.zeros(2), [True, False])["accuracy"], .5)

    def test_hybrid_scale_is_fit_only(self):
        train = np.array([[1., 10.], [-1., -10.]])
        np.testing.assert_array_equal(weighted_hybrid(np.array([[2., -20.]]), train), [0])

    def test_swapped_duplicate(self):
        first = {"anchor_text": "anchor", "text_a": "a", "text_b": "b",
                 "text_a_is_closer": True}
        second = dict(first, text_a="B!", text_b="A!", text_a_is_closer=False)
        self.assertEqual(clean([first, second])[1]["duplicates"], 1)

    def test_segmentation_keeps_words_and_order(self):
        text = " ".join(f"Sentence {i} has a few words." for i in range(75))
        self.assertEqual(len(segments(text)), 10)
        self.assertEqual(" ".join(segments(text)), text)
        self.assertEqual(segments("A short story."), ["A short story."])
