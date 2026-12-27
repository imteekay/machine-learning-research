import unittest

import numpy as np

import benchmark as b


class BenchmarkTests(unittest.TestCase):
    def test_clean_graph_effects_and_clamp(self):
        graph = ((0, 1), (1, 2), (2, 3))
        weights = np.zeros((b.NODES, b.NODES))
        weights[0, 1], weights[1, 2], weights[2, 3] = 0.5, -0.5, 0.8
        targets = (0, 1, 7)
        expected = np.zeros((len(targets), 2, b.NODES))
        expected[0, 1, :4] = [1, 0.5, -0.25, -0.2]
        expected[1, 1, 1:4] = [1, -0.5, -0.4]
        expected[2, 1, 7] = 1
        expected[:, 0] = -expected[:, 1]
        predicted = b.predicted_effects(graph, weights, targets)
        np.testing.assert_allclose(predicted, expected)

        # With no disturbances, the independent sampler gives exact effects.
        measured = b.measured_effects(graph, weights, np.zeros(b.NODES), targets, np.random.default_rng(42))
        np.testing.assert_allclose(measured, expected)
        for i, target in enumerate(targets):
            measured[i, :, target] = 999
        self.assertAlmostEqual(b.effect_rmse(predicted, measured, targets), 0.0)

    def test_clean_graph_ols(self):
        graph = ((3, 0), (0, 2))
        weights = np.zeros((b.NODES, b.NODES))
        weights[3, 0], weights[0, 2] = 0.6, -0.4
        train = b.sample(graph, weights, np.ones(b.NODES), 10_000, np.random.default_rng(1))
        model = b.Fitter(train).fit(graph)
        np.testing.assert_allclose(model[0], weights, atol=0.03)
        self.assertTrue(np.isfinite(b.observational_nll(model, train)))

    def test_candidates_and_budget(self):
        graph = ((0, 1), (1, 2))
        options = dict(b.candidates(graph, touched=((0, 1),)))
        self.assertNotIn((2, 0), options)
        self.assertNotIn((0, 1), options)
        self.assertIn((0, 2), options)
        result, edits = b.select_edits(graph, rng=np.random.default_rng(1))
        self.assertEqual(len(set(edits)), 2)
        self.assertEqual(set(graph) ^ set(result), set(edits))
        self.assertIsNotNone(b.topological_order(result))
        self.assertEqual(b.structural_hamming(((1, 0),), ((0, 1),)), 1)

    def test_corruption_and_split_are_well_formed(self):
        self.assertTrue(set(b.SEEDS["pilot"]).isdisjoint(b.SEEDS["confirmatory"]))
        for seed in range(10):
            rng = np.random.default_rng(seed)
            graph, _, _ = b.make_graph(rng)
            initial = b.corrupt(graph, rng)
            self.assertEqual(len(set(graph) - set(initial)), 1)
            self.assertEqual(len(set(initial) - set(graph)), 1)
            self.assertIsNotNone(b.topological_order(initial))
            validation, test = b.target_split(rng)
            self.assertEqual((len(validation), len(test)), (4, 4))
            self.assertEqual(set(validation) | set(test), set(range(b.NODES)))

    def test_complete_reproducible_graph(self):
        rows = list(b.run_graph(90))
        self.assertEqual(rows, list(b.run_graph(90)))
        self.assertEqual(tuple(row["arm"] for row in rows), b.ARMS)
        self.assertTrue(all(np.isfinite(row["effect_rmse"]) for row in rows))
        self.assertEqual(rows[-1]["structural_hamming"], 0)
        self.assertEqual(b.summarize(rows, "pilot")["verdict"], "pilot_only")


if __name__ == "__main__":
    unittest.main()
