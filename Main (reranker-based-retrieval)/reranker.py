"""RMM-inspired residual adapters and citation-reward REINFORCE, using NumPy.

The encoder stays frozen. Training samples an ordered list without replacement
with Gumbel-max; evaluation uses deterministic scores. No LLM is called here.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass
class Selection:
    indices: list
    scores: list
    query: np.ndarray
    memories: np.ndarray
    training: bool
    version: int


class ReflectiveReranker:
    def __init__(self, dimension, learning_rate=0.001, temperature=1.0,
                 baseline=0.0, seed=42, max_grad_norm=1.0):
        if dimension <= 0 or not isinstance(dimension, int):
            raise ValueError("dimension must be a positive integer")
        if not all(np.isfinite(x) for x in
                   (learning_rate, temperature, baseline, max_grad_norm)):
            raise ValueError("hyperparameters must be finite")
        if learning_rate <= 0 or temperature <= 0 or max_grad_norm <= 0:
            raise ValueError("learning rate, temperature and gradient norm must be positive")
        self.dimension = dimension
        self.learning_rate = learning_rate
        self.temperature = temperature
        self.baseline = baseline
        self.max_grad_norm = max_grad_norm
        self.rng = np.random.default_rng(seed)
        self.query_weights = np.zeros((dimension, dimension))
        self.memory_weights = np.zeros((dimension, dimension))
        self.updates = 0

    def _inputs(self, query, memories):
        q = np.asarray(query, dtype=float)
        m = np.asarray(memories, dtype=float)
        if q.shape != (self.dimension,) or m.ndim != 2 or m.shape[1] != self.dimension:
            raise ValueError("embedding dimensions do not match reranker")
        if not np.isfinite(q).all() or not np.isfinite(m).all():
            raise ValueError("embeddings must be finite")
        # Normalization makes a zero-initialized adapter agree with cosine retrieval.
        q = q / max(np.linalg.norm(q), 1e-12)
        m = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
        return q, m

    def select(self, query, memories, top_m=5, training=False):
        if not isinstance(top_m, int) or top_m < 0:
            raise ValueError("top_m must be a nonnegative integer")
        q, m = self._inputs(query, memories)
        adapted_q = q + self.query_weights @ q
        adapted_m = m + m @ self.memory_weights.T
        scores = adapted_m @ adapted_q
        remaining = list(range(len(m)))
        chosen = []
        for _ in range(min(top_m, len(m))):
            logits = scores[remaining] / self.temperature
            if training:
                logits = logits + self.rng.gumbel(size=len(remaining))
            position = int(np.argmax(logits))
            chosen.append(remaining.pop(position))
        return Selection(chosen, scores.tolist(), q.copy(), m.copy(), training, self.updates)

    def update(self, selection, cited_positions):
        """Citations are zero-based positions in the *selected* list, never node IDs.

        Each selected entry receives +1 if cited, -1 otherwise. Optimize its
        conditional log-probability under sampling without replacement. Gradients
        are calculated before either adapter is changed, then clipped jointly.
        """
        if not selection.training:
            raise ValueError("cannot train on a deterministic selection")
        if selection.version != self.updates:
            raise ValueError("selection is stale or has already been used")
        cited = set(cited_positions)
        if any(type(i) is not int or i < 0 or i >= len(selection.indices) for i in cited):
            raise ValueError("citation position is outside selected memories")
        if not selection.indices:
            return {"loss": 0.0, "rewards": [], "updated": False}
        q, m = selection.query, selection.memories
        aq = q + self.query_weights @ q
        am = m + m @ self.memory_weights.T
        scores = am @ aq
        ds = np.zeros(len(m))
        remaining = list(range(len(m)))
        rewards, loss = [], 0.0
        for index in selection.indices:
            logits = scores[remaining] / self.temperature
            logits -= logits.max()
            log_probs = logits - np.log(np.exp(logits).sum())
            probs = np.exp(log_probs)
            pos = remaining.index(index)
            reward = 1.0 if len(rewards) in cited else -1.0
            advantage = reward - self.baseline
            loss -= advantage * log_probs[pos]
            rewards.append(reward)
            ds[remaining] -= advantage * probs / self.temperature
            ds[index] += advantage / self.temperature
            remaining.pop(pos)
        ds /= len(rewards)
        grad_q = np.outer(ds @ am, q)
        grad_m = np.outer(aq, ds @ m)
        norm = np.sqrt(np.square(grad_q).sum() + np.square(grad_m).sum())
        scale = min(1.0, self.max_grad_norm / max(norm, 1e-12))
        self.query_weights += self.learning_rate * scale * grad_q
        self.memory_weights += self.learning_rate * scale * grad_m
        self.updates += 1
        return {"loss": float(loss / len(rewards)), "rewards": rewards, "updated": True}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        config = {key: getattr(self, key) for key in
                  ("dimension", "learning_rate", "temperature", "baseline", "max_grad_norm")}
        # A file handle avoids numpy silently appending an extension.
        with path.open("wb") as stream:
            np.savez_compressed(stream, query_weights=self.query_weights,
                                memory_weights=self.memory_weights,
                                config=json.dumps(config), updates=self.updates,
                                rng=json.dumps(self.rng.bit_generator.state))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            instance = cls(**json.loads(str(data["config"])))
            for name in ("query_weights", "memory_weights"):
                weights = data[name]
                if weights.shape != (instance.dimension, instance.dimension) or not np.isfinite(weights).all():
                    raise ValueError("invalid adapter weights in checkpoint")
                setattr(instance, name, weights.copy())
            instance.updates = int(data["updates"])
            instance.rng.bit_generator.state = json.loads(str(data["rng"]))
        return instance
