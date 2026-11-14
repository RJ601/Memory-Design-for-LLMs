from datetime import datetime
import json
import sys
import types

import numpy as np
import pytest

import controller
from episodic import EpisodicMemory
import prompts
from reranker import ReflectiveReranker
from semantic import SemanticMemory
from working import WorkingMemory


class Encoder:
    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0.0] for _ in texts])

    def get_sentence_embedding_dimension(self):
        return 2


def memory(training=True):
    em = EpisodicMemory(Encoder(), reranker=ReflectiveReranker(2),
                        candidate_k=1, top_m=1, neighbours=3, training=training)
    now = datetime.now().isoformat()
    for index, embedding in enumerate(([1, 0], [0, 1], [-1, 0])):
        em.nodes[index] = {"id": index, "embedding": embedding,
                           "related_node_ids": [1, 99] if index == 0 else [],
                           "packets": [{"query": f"question {index}", "response": "answer"}],
                           "last_accessed": now, "retrieval_count": 0}
    return em


def test_neighbours_compete_and_only_selected_nodes_gain_heat():
    em = memory(training=False)
    packets = em.retrieve("question")
    assert em.last_retrieval["candidate_node_ids"] == [0, 1]
    assert em.last_retrieval["selected_node_ids"] == [0]
    assert packets[0]["memory_id"] == "E1"
    assert [n["retrieval_count"] for n in em.nodes.values()] == [1, 0, 0]
    assert "memory_id" not in em.nodes[0]["packets"][0]
    assert not em.reflect(["E1"])["updated"]


def test_one_citation_rewards_whole_multi_packet_node():
    em = memory()
    for n in em.nodes.values():
        n["packets"].append({"query": "follow up", "response": "more"})
    packets = em.retrieve("question")
    assert [p["memory_id"] for p in packets] == ["E1", "E1"]
    assert em.reflect(["E1"])["rewards"] == [1.0]
    assert not em.reflect(["E1"])["updated"]


def test_empty_memory_clears_previous_selection():
    em = memory()
    em.retrieve("question")
    em.nodes.clear()
    assert em.retrieve("question") == []
    assert not em.reflect([])["updated"]


@pytest.mark.parametrize("reply", ["not JSON", '[]', '{"answer": "", "citations": []}',
    '{"answer": "a", "citations": ["E99"]}', '{"answer": "a", "citations": "E1"}',
    '{"answer": "a", "citations": [true]}'])
def test_invalid_attributions_rejected(reply):
    with pytest.raises(ValueError):
        prompts.parse_attributed_answer(reply, {"E1"})


def test_answer_and_citations_share_one_model_call(monkeypatch):
    calls = []
    def fake_call(messages, fmt):
        calls.append((messages, fmt))
        return json.dumps({"answer": "Paris", "citations": ["E1", "E1"]})
    monkeypatch.setattr(prompts, "_call_model", fake_call)
    packet = {"query": "I live in Paris", "response": "OK", "memory_id": "E1"}
    assert prompts.attributed_completion("system", "Where?", [], {}, [packet]) == ("Paris", ["E1"])
    assert len(calls) == 1 and calls[0][1] == "json"
    assert "[E1]" in calls[0][0][0]["content"]


def test_controller_learns_from_citations_and_logs_clean_answer(monkeypatch):
    em = memory()
    monkeypatch.setattr(controller, "attributed_completion", lambda *args: ("Paris", ["E1"]))
    prediction, info = controller.answer("Where?", WorkingMemory(), em, SemanticMemory(Encoder()))
    assert prediction == "Paris"
    assert info["reflection"]["rewards"] == [1.0]
    assert info["retrieval"]["selected_node_ids"]
    assert info["citations"] == ["E1"]
    assert info["error"] is None


def test_failed_generation_does_not_train(monkeypatch):
    em = memory()
    def fail(*args):
        raise prompts.LLMError("bad response")
    monkeypatch.setattr(controller, "attributed_completion", fail)
    prediction, info = controller.answer("Where?", WorkingMemory(), em, SemanticMemory(Encoder()))
    assert prediction == "" and info["error"] == "bad response"
    assert em.reranker.updates == 0


def test_over_budget_context_does_not_call_generator_or_train(monkeypatch):
    em = memory()
    monkeypatch.setattr(controller, "get_context_window", lambda: 1)
    def unexpected(*args):
        pytest.fail("generator must not receive over-budget context")
    monkeypatch.setattr(controller, "attributed_completion", unexpected)
    _, info = controller.answer("Where?", WorkingMemory(), em, SemanticMemory(Encoder()))
    assert info["still_over_budget"] and info["error"]
    assert em.reranker.updates == 0


def test_similarity_ablation_uses_cosine_without_training():
    em = memory()
    em.reranker = None
    assert em.retrieve("question")[0]["query"] == "question 0"
    assert not em.reflect(["E1"])["updated"]


def test_cli_defaults_and_invalid_sizes():
    args = controller.parse_args([])
    assert args.mode == "online" and args.limit is None
    with pytest.raises(SystemExit):
        controller.parse_args(["--candidate-k", "2", "--top-m", "3"])


def test_real_answer_path_counts_single_transport_call(monkeypatch):
    def fake_chat(**kwargs):
        return {"message": {"content": '{"answer":"Paris","citations":["E1"]}'},
                "prompt_eval_count": 100, "eval_count": 15}
    monkeypatch.setattr(prompts.ollama, "chat", fake_chat, raising=False)
    em = memory()
    prediction, info = controller.answer("Where?", WorkingMemory(), em, SemanticMemory(Encoder()))
    assert prediction == "Paris" and info["reflection"]["updated"]
    assert info["tokens"] == {"calls": 1, "prompt_tokens": 100,
                              "completion_tokens": 15, "total_tokens": 115}


def test_exhausted_invalid_citations_count_retries_without_training(monkeypatch):
    def fake_chat(**kwargs):
        return {"message": {"content": '{"answer":"Paris","citations":["E99"]}'},
                "prompt_eval_count": 10, "eval_count": 5}
    monkeypatch.setattr(prompts.ollama, "chat", fake_chat, raising=False)
    em = memory()
    _, info = controller.answer("Where?", WorkingMemory(), em, SemanticMemory(Encoder()))
    assert info["error"] and not info["reflection"]["updated"]
    assert info["tokens"]["calls"] == prompts.MAX_RETRIES
    assert em.reranker.updates == 0


def test_full_runner_processes_all_conversations_and_isolates_outputs(monkeypatch, tmp_path):
    encoder_module = types.ModuleType("sentence_transformers")
    encoder_module.SentenceTransformer = lambda name: Encoder()
    monkeypatch.setitem(sys.modules, "sentence_transformers", encoder_module)
    monkeypatch.setattr(controller, "bleu1_score", lambda *args: 1.0)
    monkeypatch.setattr(controller, "attributed_completion", lambda *args: ("Paris", []))
    samples = [{"sample_id": str(i), "conversation": {
        "speaker_a": "A", "speaker_b": "B", "session_1": [
            {"speaker": "A", "text": "Paris"}, {"speaker": "B", "text": "OK"}]},
        "qa": [{"question": "Where?", "answer": "Paris", "category": 1}]} for i in range(2)]
    data = tmp_path / "data.json"
    data.write_text(json.dumps(samples))
    output = tmp_path / "run"
    controller.main(["--data-path", str(data), "--output-dir", str(output)])
    trajectory = json.loads((output / "trajectory_qwen.json").read_text())
    summary = json.loads((output / "summary_qwen.json").read_text())
    assert len(trajectory) == 2 and summary["questions"] == 2
    assert summary["retrieval_config"]["mode"] == "online"
    assert sorted(p.name for p in output.glob("*.npz")) == ["reranker_0.npz", "reranker_1.npz"]
    import working, episodic, semantic
    for module in (working, episodic, semantic):
        assert str(output) in module.SAVE_PATH
