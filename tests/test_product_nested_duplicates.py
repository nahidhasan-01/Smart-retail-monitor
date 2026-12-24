"""Geometric guardrails for the versioned product-fragment policy."""

import itertools
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from product_nested_duplicates_v1 import filter_with_details, suppress_nested_duplicates


class NestedProductTests(unittest.TestCase):
    outer = [0, 0, 100, 100, 0.9, 0]
    fragment = [20, 50, 70, 90, 0.3, 0]

    def test_full_low_confidence_fragment_removed(self):
        kept, removed = filter_with_details([self.outer, self.fragment])
        self.assertEqual(kept.tolist(), [self.outer])
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0]["index"], 1)
        self.assertEqual(removed[0]["containing_index"], 0)
        self.assertEqual(removed[0]["containment"], 1)

    def test_partial_overlap_keeps_separate_products(self):
        other = [80, 20, 130, 60, 0.3, 0]
        self.assertEqual(suppress_nested_duplicates([self.outer, other]).tolist(), [self.outer, other])

    def test_nearly_contained_but_below_fixed_boundary_is_kept(self):
        other = [51.1, 0, 101.1, 100, 0.3, 0]
        self.assertEqual(len(suppress_nested_duplicates([self.outer, other])), 2)

    def test_exact_containment_boundary_is_removed(self):
        other = [51, 0, 101, 100, 0.3, 0]
        self.assertEqual(suppress_nested_duplicates([self.outer, other]).tolist(), [self.outer])

    def test_similarly_sized_nested_predictions_are_kept(self):
        other = [5, 5, 95, 95, 0.3, 0]
        self.assertEqual(len(suppress_nested_duplicates([self.outer, other])), 2)

    def test_exact_area_ratio_half_is_removed(self):
        other = [0, 0, 50, 100, 0.3, 0]
        self.assertEqual(suppress_nested_duplicates([self.outer, other]).tolist(), [self.outer])

    def test_higher_confidence_small_product_is_kept(self):
        other = [20, 50, 70, 90, 0.95, 0]
        self.assertEqual(len(suppress_nested_duplicates([self.outer, other])), 2)

    def test_confidence_gap_below_quarter_is_kept(self):
        other = [20, 50, 70, 90, 0.651, 0]
        self.assertEqual(len(suppress_nested_duplicates([self.outer, other])), 2)

    def test_exact_confidence_gap_is_removed(self):
        outer = [0, 0, 100, 100, 0.75, 0]
        other = [20, 50, 70, 90, 0.5, 0]
        self.assertEqual(suppress_nested_duplicates([outer, other]).tolist(), [outer])

    def test_different_class_names_cannot_suppress_each_other(self):
        # Class IDs 0 and 1 represent distinct product/person class names.
        other = [20, 50, 70, 90, 0.3, 1]
        self.assertEqual(len(suppress_nested_duplicates([self.outer, other])), 2)

    def test_permuting_rows_keeps_same_boxes_and_relative_order(self):
        separate = [200, 0, 250, 50, 0.7, 0]
        for rows in itertools.permutations([self.outer, self.fragment, separate]):
            expected = [r for r in rows if r != self.fragment]
            self.assertEqual(suppress_nested_duplicates(rows).tolist(), expected)

    def test_empty_shape(self):
        self.assertEqual(suppress_nested_duplicates([]).shape, (0, 6))

    def test_input_not_mutated(self):
        data = np.array([self.outer, self.fragment], dtype=np.float32)
        before = data.copy()
        suppress_nested_duplicates(data)
        np.testing.assert_array_equal(data, before)

    def test_rejects_malformed_or_invalid_rows(self):
        for rows in ([[0, 0, 2, 2, .5]], [[0, 0, 0, 10, .5, 0]],
                     [[0, 0, 10, 10, float("nan"), 0]], [[0, 0, 10, 10, .5, .1]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                suppress_nested_duplicates(rows)


if __name__ == "__main__":
    unittest.main()
