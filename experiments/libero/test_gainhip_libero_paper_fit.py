import unittest

from experiments.libero.gainhip_libero_paper_fit import (
    CASES, EEF_METRIC, FIXED_HORIZONS, OBJECT_METRIC, choose, development_references, selection_terms,
)


def native(value):
    return {case: {EEF_METRIC: value} for case in CASES}


def fixed(value):
    return {
        f"fixed_{horizon}": {case: {EEF_METRIC: value, OBJECT_METRIC: value} for case in CASES}
        for horizon in FIXED_HORIZONS
    }


class DevelopmentSelectionTest(unittest.TestCase):
    def setUp(self):
        self.reference = development_references(
            {name: native(10.0) for name in ("pretrain", "balanced050", "old_adapted")},
            fixed(10.0),
        )

    def terms(self, step, native_rmse, fixed_rmse, overrides):
        queries = fixed(fixed_rmse)
        for protocol, case, metric, value in overrides:
            queries[protocol][case][metric] = value
        return selection_terms(step, native(native_rmse), queries, self.reference)

    def test_fixed_query_regression_prevents_pass_despite_better_native_error(self):
        passing = self.terms(150, 9.0, 9.0, [])
        failing = self.terms(300, 2.0, 2.0, [("fixed_32", "nominal", OBJECT_METRIC, 12.0)])
        self.assertLess(failing["score"], passing["score"])
        self.assertEqual(failing["criterion_ratios"]["fixed_32"][OBJECT_METRIC]["nominal"], 1.2)
        self.assertFalse(failing["passes_all_dev_references"])
        self.assertEqual(choose([failing, passing]), (passing, "all_dev_references_met"))

    def test_fallback_limits_worst_regression_and_excludes_initial_weights(self):
        initial = self.terms(0, 5.0, 5.0, [])
        lower_mean = self.terms(150, 3.0, 4.0, [("fixed_32", "nominal", OBJECT_METRIC, 16.0)])
        lower_worst = self.terms(300, 9.0, 9.0, [("fixed_10", "nominal", EEF_METRIC, 11.0)])
        self.assertLess(lower_mean["score"], lower_worst["score"])
        self.assertEqual(choose([initial, lower_mean, lower_worst]), (lower_worst, "no_trained_candidate_met_all"))

    def test_shift_criterion_is_equal_mean_of_seven_case_ratios(self):
        shifted = next(case for case in CASES if case != "nominal")
        result = self.terms(150, 10.0, 10.0, [("fixed_10", shifted, EEF_METRIC, 17.0)])
        self.assertAlmostEqual(result["criterion_ratios"]["fixed_10"][EEF_METRIC]["mean_seven_shifts"], 1.1)


if __name__ == "__main__":
    unittest.main()
