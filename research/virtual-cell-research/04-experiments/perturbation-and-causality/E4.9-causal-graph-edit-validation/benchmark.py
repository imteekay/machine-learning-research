"""Compare edit-ranking signals on abstract linear Gaussian DAGs."""

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np


NODES = 8
SIGNS = np.array([-1.0, 1.0])
ARMS = ("intervention", "observational", "random", "unchanged", "known_graph")
SEEDS = {"pilot": range(8), "confirmatory": range(1000, 1160)}


def topological_order(graph):
    """Graphs are tuples of (parent, child) edges with labels 0...7."""
    incoming = [0] * NODES
    outgoing = [[] for _ in range(NODES)]
    for parent, child in graph:
        incoming[child] += 1
        outgoing[parent].append(child)
    ready = [i for i in range(NODES) if incoming[i] == 0]
    for node in ready:
        for child in outgoing[node]:
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
    return ready if len(ready) == NODES else None


def candidates(graph, touched=()):
    edges = set(graph)
    for parent in range(NODES):
        for child in range(NODES):
            edge = (parent, child)
            if parent == child or edge in touched:
                continue
            edited = tuple(sorted(edges ^ {edge}))
            if topological_order(edited) is not None:
                yield edge, edited


def make_graph(rng):
    order = [int(i) for i in rng.permutation(NODES)]
    while True:
        edges = tuple(sorted(
            (parent, child) for i, parent in enumerate(order)
            for child in order[i + 1:] if rng.random() < 0.30
        ))
        if len(edges) >= 5:
            break
    weights = np.zeros((NODES, NODES))
    for parent, child in edges:
        weights[parent, child] = rng.choice(SIGNS) * rng.uniform(0.4, 1.0)
    return edges, weights, rng.uniform(0.7, 1.3, NODES)


def corrupt(graph, rng):
    deleted = graph[int(rng.integers(len(graph)))]
    reduced = tuple(edge for edge in graph if edge != deleted)
    alternatives = [edited for edge, edited in candidates(reduced) if edge not in graph]
    return alternatives[int(rng.integers(len(alternatives)))]


def sample(graph, weights, noise, n, rng, clamp=None):
    values = rng.normal(size=(n, NODES)) * noise
    for node in topological_order(graph):
        if clamp is not None and node == clamp[0]:
            values[:, node] = clamp[1]
        else:
            values[:, node] += values @ weights[:, node]
    return values


def target_split(rng):
    targets = tuple(int(i) for i in rng.permutation(NODES))
    return targets[:4], targets[4:]


def measured_effects(graph, weights, noise, targets, rng):
    control = sample(graph, weights, noise, 512, rng).mean(axis=0)
    return np.array([
        [sample(graph, weights, noise, 512, rng, (target, sign)).mean(axis=0) - control
         for sign in SIGNS]
        for target in targets
    ])


class Fitter:
    def __init__(self, train):
        self.train = train
        self.cache = {}

    def fit(self, graph):
        weights = np.zeros((NODES, NODES))
        intercepts = np.empty(NODES)
        variances = np.empty(NODES)
        parents_by_node = [[] for _ in range(NODES)]
        for parent, child in graph:
            parents_by_node[child].append(parent)
        for node, parents in enumerate(parents_by_node):
            key = node, tuple(parents)
            if key not in self.cache:
                x = np.column_stack((np.ones(len(self.train)), self.train[:, parents]))
                y = self.train[:, node]
                coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
                variance = max(1e-12, float(np.mean((y - x @ coefficients) ** 2)))
                self.cache[key] = coefficients, variance
            coefficients, variances[node] = self.cache[key]
            intercepts[node] = coefficients[0]
            weights[parents, node] = coefficients[1:]
        return weights, intercepts, variances


def observational_nll(model, values):
    weights, intercepts, variances = model
    residuals = values - (values @ weights + intercepts)
    return float(0.5 * np.mean(np.log(2 * np.pi * variances) + residuals**2 / variances))


def predicted_effects(graph, weights, targets):
    # Clamping at the fitted observational mean plus a shift cancels intercepts.
    deltas = np.zeros((len(targets), NODES))
    rows = np.arange(len(targets))
    for node in topological_order(graph):
        deltas[:, node] = deltas @ weights[:, node]
        deltas[rows[np.asarray(targets) == node], node] = 1.0
    return deltas[:, None, :] * SIGNS[None, :, None]


def effect_rmse(predicted, measured, targets):
    mask = np.broadcast_to(np.array(targets)[:, None, None] != np.arange(NODES), predicted.shape)
    return float(np.sqrt(np.mean((predicted[mask] - measured[mask]) ** 2)))


def select_edits(initial, score=None, rng=None):
    graph, touched = initial, []
    for _ in range(2):
        options = list(candidates(graph, touched))
        if score is None:
            edge, graph = options[int(rng.integers(len(options)))]
        else:
            edge, graph = min(options, key=lambda option: score(option[1]))
        touched.append(edge)
    return graph, touched


def structural_hamming(graph, truth):
    differing = set(graph) ^ set(truth)
    reversals = sum((child, parent) in differing for parent, child in differing) // 2
    return len(differing) - reversals


def run_graph(seed):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(8)]
    true_graph, weights, noise = make_graph(streams[0])
    initial = corrupt(true_graph, streams[1])
    fitter = Fitter(sample(true_graph, weights, noise, 256, streams[2]))
    observational = sample(true_graph, weights, noise, 256, streams[3])
    validation_targets, test_targets = target_split(streams[4])
    validation = measured_effects(true_graph, weights, noise, validation_targets, streams[5])

    def intervention_loss(graph):
        predictions = predicted_effects(graph, fitter.fit(graph)[0], validation_targets)
        return effect_rmse(predictions, validation, validation_targets)

    selected = {
        "intervention": select_edits(initial, score=intervention_loss),
        "observational": select_edits(initial, score=lambda g: observational_nll(fitter.fit(g), observational)),
        "random": select_edits(initial, rng=streams[6]),
        "unchanged": (initial, []),
        "known_graph": (true_graph, []),
    }

    # Access the held-out outcomes and structural truth only for evaluation.
    test = measured_effects(true_graph, weights, noise, test_targets, streams[7])
    correct_toggles = set(initial) ^ set(true_graph)
    for arm, (graph, edits) in selected.items():
        predictions = predicted_effects(graph, fitter.fit(graph)[0], test_targets)
        yield {
            "seed": seed,
            "arm": arm,
            "validation_targets": ",".join(map(str, validation_targets)),
            "test_targets": ",".join(map(str, test_targets)),
            "effect_rmse": effect_rmse(predictions, test, test_targets),
            "structural_hamming": structural_hamming(graph, true_graph),
            "edit_precision": sum(edge in correct_toggles for edge in edits) / len(edits) if edits else None,
        }


def summarize(rows, mode):
    seeds = sorted({row["seed"] for row in rows})
    keyed = {(row["seed"], row["arm"]): row for row in rows}

    def values(arm, metric):
        return np.array([keyed[seed, arm][metric] for seed in seeds], dtype=float)

    averages = {}
    for arm in ARMS:
        averages[arm] = {
            "mean_effect_rmse": float(values(arm, "effect_rmse").mean()),
            "mean_structural_hamming": float(values(arm, "structural_hamming").mean()),
            "mean_edit_precision": float(values(arm, "edit_precision").mean()) if arm in ARMS[:3] else None,
        }
    intervention = values("intervention", "effect_rmse")
    observation = values("observational", "effect_rmse")
    gain = observation - intervention
    relative = float(gain.mean() / observation.mean())
    draws = np.random.default_rng(4909).integers(len(gain), size=(10_000, len(gain)))
    absolute_ci = np.quantile(gain[draws].mean(axis=1), [0.025, 0.975]).tolist()
    relative_ci = np.quantile(
        gain[draws].mean(axis=1) / observation[draws].mean(axis=1), [0.025, 0.975]
    ).tolist()
    beats_unchanged = bool(intervention.mean() < values("unchanged", "effect_rmse").mean())
    if mode == "pilot":
        verdict = "pilot_only"
    elif relative >= 0.10 and absolute_ci[0] > 0 and beats_unchanged:
        verdict = "supported"
    elif relative_ci[1] < 0.10:
        verdict = "not_supported"
    else:
        verdict = "inconclusive"
    return {
        "mode": mode,
        "graph_count": len(seeds),
        "seed_range_inclusive": [seeds[0], seeds[-1]],
        "arms": averages,
        "paired_mean_rmse_reduction": float(gain.mean()),
        "paired_rmse_reduction_ci95": absolute_ci,
        "relative_rmse_reduction": relative,
        "relative_rmse_reduction_ci95": relative_ci,
        "beats_unchanged": beats_unchanged,
        "verdict": verdict,
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run the separate smoke seed block")
    args = parser.parse_args()
    mode = "pilot" if args.quick else "confirmatory"
    started = time.perf_counter()
    rows = [row for seed in SEEDS[mode] for row in run_graph(seed)]
    summary = summarize(rows, mode)
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    output = Path(__file__).resolve().parent / "results" / mode
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_graph.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = json.dumps(summary, indent=2, allow_nan=False)
    (output / "summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
