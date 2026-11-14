
# RMM-inspired reranker for the hierarchical memory prototype

This variant adds a trainable **episodic (mid-term) memory reranker** to the
existing working / episodic / semantic architecture. The similarity-based
implementation remains in its original directory as the experimental baseline.
The dataset is reused from that directory; generated memories/results are not.

## Mechanism

1. Freeze the existing `all-MiniLM-L6-v2` sentence encoder. Retrieve the 20 most
   similar episodic nodes by cosine similarity, then expand the candidate pool
   with up to 3 linked neighbours per seed (deduplicated; dangling links ignored).
2. Normalize embeddings and apply separate zero-initialized residual linear
   adapters: `q' = q + Wq q`, `m' = m + Wm m`. Rank by `q' dot m'`, selecting
   5 nodes. All packets of a selected node share its prompt-local ID (`E1`, etc.).
3. In `online` mode, sample without replacement with Gumbel-max over
   `score / temperature` at each selection step. In `frozen` mode, use stable,
   deterministic score order. Only selected nodes gain retrieval heat.
4. Generate a short answer and an explicit list of supporting episodic IDs in
   **one JSON response**. Semantic/working-only evidence yields no episodic
   citations. Unknown IDs and malformed responses are rejected by the existing
   bounded retry loop. Retries count toward token and call totals.
5. In online mode, cited selected nodes receive +1 and uncited selected nodes -1.
   Apply gradient ascent to the mean reward-minus-baseline weighted conditional
   log-probabilities of the sampled nodes (REINFORCE). Compute gradients for both
   adapters before updating either and clip their joint norm to 1. The returned
   answer alone is used for F1/BLEU; ground-truth answers and LoCoMo evidence
   annotations are never used as rewards.

This follows the residual-adapter and retrospective citation-feedback ideas in
Tan et al., *In Prospect and Retrospect: Reflective Memory Management for
Long-term Personalized Dialogue Agents*, arXiv:2503.08026v2, Sections 6.1–6.3.
It integrates with the proposal's MTM retrieval stage; semantic retrieval and
memory organization retain their baseline behavior. This is an adaptation rather
than a reproduction of the paper: it uses the repository's encoder, linked-node
organization and LoCoMo evaluation, normalized inputs, NumPy gradients with SGD,
and an explicit sequential sampling policy. It does not add prospective reflection.
The paper's K=20/M=5 defaults apply to seeds/final nodes; linked neighbours can
expand the pool beyond K. Learning rate 0.001, temperature 1, reward baseline 0,
and seed 42 are configurable implementation defaults, not claimed paper settings.

## Setup and run

From the repository root, install Python dependencies and make the configured
Ollama models available locally (`qwen2.5:3b` or `llama3.2:3b` in `prompts.py`):

```powershell
python -m pip install -r "Main (reranker-based-retrieval)/requirements.txt"
ollama pull qwen2.5:3b
python "Main (reranker-based-retrieval)/controller.py" qwen --mode online --limit 1
```

Omit `--limit` to evaluate all conversations. Additional options:
`--candidate-k`, `--top-m`, `--neighbours`, `--learning-rate`, `--temperature`,
`--reward-baseline`, `--seed`, `--data-path`, `--output-dir`, and `--checkpoint`.
Use `--help` for details. A context that still exceeds the estimated input budget
after working-memory trimming is logged as a failed question without generation
or training; the runner does not silently send an oversized prompt.

Each run defaults to `output/<model>_<mode>/`, containing trajectory/summary JSON,
the latest memory dumps, and `reranker_<conversation-index>.npz` checkpoints.
Use a distinct `--output-dir` for each hyperparameter experiment; reusing one
directory overwrites files. Checkpoints include both adapters, hyperparameters,
update count, and RNG state; use the same encoder when loading a checkpoint.
Checkpoint hyperparameters take precedence over CLI adapter settings.

Adapters start fresh per conversation by default, avoiding personalization leakage
between users. `--checkpoint` initializes each conversation independently from
the supplied checkpoint; it does not restore conversation memory or evaluation
position. With an explicit checkpoint, keep training and evaluation conversations
separate. Checkpoints are saved after each completed conversation.

## Ablations and evaluation

```powershell
# Citation feedback with online adaptation (questions update later retrievals).
python "Main (reranker-based-retrieval)/controller.py" qwen --mode online
# Deterministic learned retrieval on held-out data, without updates.
python "Main (reranker-based-retrieval)/controller.py" qwen --mode frozen --checkpoint "path/to/reranker_0.npz" --data-path "path/to/heldout.json"
# Same candidate/final budget and attribution prompt, cosine selection only.
python "Main (reranker-based-retrieval)/controller.py" qwen --mode similarity
```

Without a checkpoint, frozen adapters start at zero and initially match cosine
ranking. Compare these controlled modes to isolate adaptation; the original
baseline uses different retrieval budgets and an answer-only prompt. Online
evaluation is sequential adaptation, not a frozen held-out accuracy estimate.

Trajectories retain F1/BLEU, latency, tokens and LLM calls, plus candidate/selected
node IDs, candidate scores, citations, per-node rewards and update loss. Summary
JSON includes mode/settings, update count and total question LLM calls. Prompt
token estimates include attribution instructions and memory labels. Attribution
adds output tokens, and validation retries can add calls: this design adds no
separate judge call, but does not claim zero overhead. No benchmark quality or
cost improvement has been established by the offline tests. Retrieval Recall@K
is not yet computed; dataset evidence is logged as in the baseline.

## Offline verification

```powershell
python -m pip install pytest numpy
python -m pytest "Main (reranker-based-retrieval)/tests" -q
```

Tests use synthetic embeddings and a fake generator transport. They verify
gradient correctness by finite differences, reward direction, seeded sampling,
checkpoint/RNG restoration, graph candidates and heat accounting, citation
validation, and controller success/failure paths without downloading a model.
