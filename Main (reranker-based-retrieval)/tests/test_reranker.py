import numpy as np
import pytest

from reranker import ReflectiveReranker


def test_zero_adapters_equal_cosine_and_stable_ties():
    r = ReflectiveReranker(2)
    result = r.select([2, 0], [[4, 0], [1, 0], [0, 2], [0, 0]], 10)
    assert result.indices == [0, 1, 2, 3]
    assert result.scores == [1, 1, 0, 0]
    with pytest.raises(ValueError, match="deterministic"):
        r.update(result, [0])


def test_sampling_is_seeded_without_replacement():
    memories = np.eye(6)
    a, b = ReflectiveReranker(6), ReflectiveReranker(6)
    results = [a.select(np.ones(6), memories, 5, True).indices for _ in range(10)]
    assert results == [b.select(np.ones(6), memories, 5, True).indices for _ in range(10)]
    assert all(len(set(x)) == 5 for x in results)
    assert len({tuple(x) for x in results}) > 1


def test_reward_improves_cited_action_probability():
    r = ReflectiveReranker(2, learning_rate=0.1)
    selection = r.select([1, 0], np.eye(2), 1, True)
    chosen = selection.indices[0]
    before = np.array(selection.scores)
    result = r.update(selection, [0])
    after = np.array(r.select([1, 0], np.eye(2), 1).scores)
    assert after[chosen] - after[1 - chosen] > before[chosen] - before[1 - chosen]
    assert result["rewards"] == [1.0]
    with pytest.raises(ValueError, match="stale"):
        r.update(selection, [0])


def test_negative_reward_reduces_action_probability():
    r = ReflectiveReranker(2, learning_rate=0.1)
    selection = r.select([1, 0], np.eye(2), 1, True)
    chosen = selection.indices[0]
    before = np.array(selection.scores)
    result = r.update(selection, [])
    after = np.array(r.select([1, 0], np.eye(2), 1).scores)
    assert after[chosen] - after[1 - chosen] < before[chosen] - before[1 - chosen]
    assert result["rewards"] == [-1.0]


def test_analytic_gradient_matches_finite_difference():
    r = ReflectiveReranker(2, learning_rate=0.001, temperature=0.7,
                          baseline=0.2, max_grad_norm=100)
    r.query_weights[:] = [[0.1, -0.2], [0.2, 0.05]]
    r.memory_weights[:] = [[-0.1, 0.15], [0.3, -0.1]]
    selection = r.select([1, 2], [[1, 0], [0, 1], [-1, 1]], 2, True)

    def objective():
        q, m = selection.query, selection.memories
        scores = (m + m @ r.memory_weights.T) @ (q + r.query_weights @ q)
        remaining, total = list(range(len(m))), 0.0
        for step, chosen in enumerate(selection.indices):
            logits = scores[remaining] / r.temperature
            logits -= logits.max()
            reward = 1 if step == 0 else -1
            total += (reward - r.baseline) * (logits[remaining.index(chosen)] - np.log(np.exp(logits).sum()))
            remaining.remove(chosen)
        return total / 2

    gradients = []
    originals = [r.query_weights.copy(), r.memory_weights.copy()]
    eps = 1e-6
    for weights in (r.query_weights, r.memory_weights):
        grad = np.zeros_like(weights)
        for index in np.ndindex(weights.shape):
            old = weights[index]
            weights[index] = old + eps
            plus = objective()
            weights[index] = old - eps
            minus = objective()
            weights[index] = old
            grad[index] = (plus - minus) / (2 * eps)
        gradients.append(grad)
    r.update(selection, [0])
    for weights, original, expected in zip((r.query_weights, r.memory_weights), originals, gradients):
        np.testing.assert_allclose((weights - original) / r.learning_rate, expected, atol=1e-8)


def test_checkpoint_roundtrip_preserves_weights_settings_and_rng(tmp_path):
    r = ReflectiveReranker(2, temperature=0.5)
    r.update(r.select([1, 0], np.eye(2), 2, True), [1])
    path = tmp_path / "model.npz"
    r.save(path)
    loaded = ReflectiveReranker.load(path)
    np.testing.assert_array_equal(r.query_weights, loaded.query_weights)
    np.testing.assert_array_equal(r.memory_weights, loaded.memory_weights)
    assert loaded.updates == 1 and loaded.temperature == 0.5
    assert loaded.select([1, 0], np.eye(2), 2, True).indices == r.select([1, 0], np.eye(2), 2, True).indices


@pytest.mark.parametrize("kwargs", [{"temperature": 0}, {"learning_rate": -1}, {"baseline": float("nan")}])
def test_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        ReflectiveReranker(2, **kwargs)


def test_empty_inputs_and_invalid_citations():
    r = ReflectiveReranker(2)
    empty = r.select([0, 0], np.empty((0, 2)), training=True)
    assert r.update(empty, []) == {"updated": False, "loss": 0.0, "rewards": []}
    with pytest.raises(ValueError):
        r.select([float("nan"), 0], np.eye(2))
    with pytest.raises(ValueError):
        r.select([1, 0, 0], np.eye(2))
    with pytest.raises(ValueError):
        r.update(r.select([1, 0], np.eye(2), 1, True), [1])
