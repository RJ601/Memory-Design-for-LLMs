# controller.py
import argparse
import json
import os
import re
import string
import time
from collections import Counter

from working import WorkingMemory
from episodic import EpisodicMemory
from semantic import SemanticMemory
from reranker import ReflectiveReranker
from prompts import (
    init_llm, get_context_window, get_max_output,                # model setup and its limits
    get_usage, reset_usage,                                      # token counters
    system_message,
    prompt_answer_question,                                      # wraps a question so the answer is short
    attributed_completion, build_attributed_messages,
    LLMError,                                                    # raised when the llm gave no valid reply
)

# ====================================================================
# settings
# ====================================================================

# which model to test: "qwen" or "llama". Run one at a time, e.g. python controller.py llama
MODEL = "qwen"

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "..", "Main (similarity-based-retrieval)", "data", "locomo10.json")
OUTPUT_DIR = os.path.join(ROOT, "output")                        # folder for all results, created on the first save
TRAJECTORY_PATH = os.path.join(OUTPUT_DIR, f"trajectory_{MODEL}.json")
SUMMARY_PATH = os.path.join(OUTPUT_DIR, f"summary_{MODEL}.json")

# no tokenizer is available through ollama, so tokens are estimated from characters.
# 3 chars per token is deliberately low (more tokens than real), so the context check errs on the safe side
CHARS_PER_TOKEN = 3


# ====================================================================
# evaluation: f1, bleu - check word overlap so not good enough
# ====================================================================

def _tokens(text):
    # lowercase, remove punctuation and the articles a/an/the, split into words
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return text.split()


def f1_score(prediction, truth):
    # word overlap between prediction and ground truth: harmonic mean of precision and recall
    pred, gold = _tokens(prediction), _tokens(truth)
    if not pred or not gold:
        return float(pred == gold)                 # both empty = 1.0, only one empty = 0.0
    common = Counter(pred) & Counter(gold)         # words in both (with counts)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred)
    recall = same / len(gold)
    return 2 * precision * recall / (precision + recall)


def bleu1_score(prediction, truth):
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    # BLEU with unigrams only (answers are too short for higher n-grams), smoothed so it is never a hard 0 by accident
    pred, gold = _tokens(prediction), _tokens(truth)
    if not pred or not gold:
        return float(pred == gold)
    return sentence_bleu([gold], pred, weights=(1, 0, 0, 0),
                         smoothing_function=SmoothingFunction().method1)


# ====================================================================
# get locomo dataset
# process to create user query, llm response pairs (dialogue)
# ====================================================================

def load_locomo():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)                        # list of 10 conversations


def create_packets(conversation):
    # turns every session into (query, response) pairs: speaker A is the user, speaker B is the agent.
    # the speaker name and the session date are written into the text, because the questions use names
    # and the temporal questions need the dates (the date lives outside the turns in locomo)
    speaker_a = conversation["speaker_a"]
    speaker_b = conversation["speaker_b"]

    # session keys look like "session_1", "session_2", ... (the "_date_time" keys are not sessions)
    numbers = sorted(int(m.group(1)) for k in conversation
                     if (m := re.fullmatch(r"session_(\d+)", k)))

    packets = []
    for n in numbers:
        date = conversation.get(f"session_{n}_date_time", "")
        query, response = "", ""

        for turn in conversation[f"session_{n}"]:
            text = turn.get("text", "").strip()
            if turn["speaker"] == speaker_a:
                if response:                       # B already answered, so this A turn starts a new packet
                    packets.append((query, response))
                    query, response = "", ""
                line = f"{speaker_a}: {text}"
                if not query:
                    line = f"({date}) {line}"      # the date goes at the start of every packet's query
                query = (query + " " + line).strip()
            else:
                response = (response + " " + f"{speaker_b}: {text}").strip()

        if query or response:                      # last packet of the session
            packets.append((query, response))
    return packets


def create_qa_pairs(sample):
    # create query answer pairs from locomo.
    # category 5 (adversarial) has no "answer" key, so it is left out
    return [qa for qa in sample["qa"] if "answer" in qa]


# ====================================================================
# add packets to working memory, evict, send to episodic and semantic
# ====================================================================

def add_packet(wm, em, sm, query, response, log):
    # add packet to working memory
    wm.add_packet(query, response)

    # if working memory full
    if not wm.is_full():
        return

    # evict working memory and get packets
    packets = wm.evict()
    try:
        wm.save()                              # writes memory/working.json
    except Exception as e:                     # a failed save must not stop the run
        log["errors"].append(f"working save failed: {type(e).__name__}: {e}")
    log["working_evictions"] += 1

    # send packets to mtm and get resulting and evicted nodes
    try:
        new_nodes, evicted_nodes = em.add_nodes(packets)
    except Exception as e:                         # one failed batch must not stop a long run
        log["errors"].append(f"episodic add_nodes failed: {type(e).__name__}: {e}")
        return
    log["episodic_evictions"] += len(evicted_nodes)

    # send packets from resulting and evicted nodes to ltm
    # (a node already marked analyzed was already sent to ltm, so it is skipped)
    # the try/finally makes sure episodic memory is saved on every path below,
    # including the early returns, because add_nodes has already changed it by this point
    try:
        pending = [n for n in new_nodes + evicted_nodes if not n["analyzed"]]
        ltm_packets = [p for n in pending for p in n["packets"]]
        if not ltm_packets:
            return
        try:
            sm.update_user_profile(ltm_packets)
            sm.generate_user_traits_and_data(ltm_packets)
        except Exception as e:
            log["errors"].append(f"semantic update failed: {type(e).__name__}: {e}")
            return                                 # not marked analyzed since ltm did not get them

        # mark nodes analyzed (not evicted ones: they are gone from episodic memory)
        for n in new_nodes:
            n["analyzed"] = True
    finally:
        # runs after the analyzed flags above are set, so the saved file has the final status
        try:
            em.save()                              # writes memory/episodic.json
        except Exception as e:                     # a failed save must not stop the run
            log["errors"].append(f"episodic save failed: {type(e).__name__}: {e}")


# ====================================================================
# system prompt from prompt.py, retrieve semantic, episodic memory
# get working memory
# check total is less than (context window - max output),
# ====================================================================

def estimate_tokens(messages):
    # rough token count of a whole message list
    return sum(len(m["content"]) for m in messages) // CHARS_PER_TOKEN + 1


def answer(question, wm, em, sm):
    # returns (prediction, info), info holds everything we record about this question
    start = time.perf_counter()                    # latency starts when the question arrives
    reset_usage()                                  # tokens of this question only: final prompt + llm response

    # system prompt from prompt.py
    system_msg = system_message()
    # retrieve semantic, episodic memory
    retrieved_semantic = sm.retrieve(question)
    retrieved_episodic = em.retrieve(question)
    # get working memory
    working = wm.retrieve()                        # a copy, so removing from it below does not touch working memory
    query = prompt_answer_question + question      # same wrapping that answer_question in prompts.py does

    # check total is less than (context window - max output),
    budget = get_context_window() - get_max_output()
    tokens = estimate_tokens(build_attributed_messages(system_msg, query, working, retrieved_semantic, retrieved_episodic))

    # if not, record the disrepency
    over_by = max(0, tokens - budget)

    # remove oldest working memory until we are under context window, record how much had to be removed
    # (only removed from this prompt, the packets stay in working memory)
    removed = 0
    while tokens > budget and working:
        working.pop(0)                             # oldest packet is first
        removed += 1
        tokens = estimate_tokens(build_attributed_messages(system_msg, query, working, retrieved_semantic, retrieved_episodic))
    still_over = tokens > budget                   # True = even with no working memory it does not fit

    # send query to llm in prompts.py
    # Parse answer text separately from validated episodic attribution IDs.
    error = None
    citations = []
    reflection = {"updated": False, "rewards": [], "loss": 0.0}
    try:
        if still_over:
            raise LLMError("retrieved context exceeds the available context budget")
        prediction, citations = attributed_completion(
            system_msg, query, working, retrieved_semantic, retrieved_episodic)
        reflection = em.reflect(citations)
    except LLMError as e:
        prediction, error = "", str(e)

    # record latency per response
    latency = time.perf_counter() - start
    # record num of tokens used per response
    usage = get_usage()

    return prediction, {
        "retrieval": dict(em.last_retrieval),
        "citations": citations,
        "reflection": reflection,
        "latency_sec": latency,
        "tokens": usage,
        "estimated_prompt_tokens": tokens,
        "context_budget": budget,
        "over_budget_by": over_by,
        "working_packets_removed": removed,
        "still_over_budget": still_over,
        "error": error,
        # everything that went into the prompt for this question, for checking retrieval later
        "context": {
            "query": query,                            # the full query sent (answer-format wrapper + question)
            "working_dialogues": working,              # working-memory packets actually sent (after trimming)
            "retrieved_episodic": retrieved_episodic,  # packets retrieved from episodic memory
            "retrieved_semantic": retrieved_semantic,  # user_profile, user_traits, user_data, agent_traits
        },
    }


# ====================================================================
# one conversation: build memory, then answer its questions
# ====================================================================

def process_conversation(sample, encoder, options):
    # each conversation gets its own fresh memory
    wm = WorkingMemory()
    # Personal adapters start fresh for each conversation unless explicitly loaded.
    reranker = None
    if options.mode != "similarity":
        reranker = (ReflectiveReranker.load(options.checkpoint) if options.checkpoint else
                    ReflectiveReranker(encoder.get_sentence_embedding_dimension(),
                        learning_rate=options.learning_rate, temperature=options.temperature,
                        baseline=options.reward_baseline, seed=options.seed))
        if reranker.dimension != encoder.get_sentence_embedding_dimension():
            raise ValueError("checkpoint dimension does not match encoder")
    em = EpisodicMemory(encoder, reranker=reranker, candidate_k=options.candidate_k,
                        top_m=options.top_m, neighbours=options.neighbours,
                        training=options.mode == "online")
    sm = SemanticMemory(encoder)

    # keep adding to memory and evicting where necessary
    # (memory organization tokens are counted separately from the per-question tokens)
    log = {"working_evictions": 0, "episodic_evictions": 0, "errors": []}
    reset_usage()
    ingest_start = time.perf_counter()
    packets = create_packets(sample["conversation"])
    for i, (query, response) in enumerate(packets, 1):
        add_packet(wm, em, sm, query, response, log)
        if i % 50 == 0:
            print(f"  [{sample['sample_id']}] added {i}/{len(packets)} packets")
    memory_tokens = get_usage()
    log["packets"] = len(packets)
    log["seconds"] = time.perf_counter() - ingest_start
    log["tokens"] = memory_tokens

    # answer the questions, keep recording all queries and responses
    questions = []
    qa_pairs = create_qa_pairs(sample)
    for i, qa in enumerate(qa_pairs, 1):
        prediction, info = answer(qa["question"], wm, em, sm)
        truth = str(qa["answer"])
        questions.append({
            "question": qa["question"],
            "ground_truth": truth,
            "prediction": prediction,
            "category": qa.get("category"),
            "evidence": qa.get("evidence", []),
            "f1": f1_score(prediction, truth),
            "bleu1": bleu1_score(prediction, truth),
            **info,
        })
        print(f"  [{sample['sample_id']}] question {i}/{len(qa_pairs)}  "
              f"f1={questions[-1]['f1']:.2f}  {info['latency_sec']:.1f}s")

    if reranker is not None:
        # Numeric sample index supplied by main avoids using dataset text as a path.
        reranker.save(os.path.join(OUTPUT_DIR, f"reranker_{options.sample_index}.npz"))
    adapter_config = None if reranker is None else {
        key: getattr(reranker, key) for key in
        ("dimension", "learning_rate", "temperature", "baseline", "max_grad_norm", "updates")}
    return {"sample_id": sample["sample_id"], "memory_organization": log,
            "reranker": adapter_config, "questions": questions}


# ====================================================================
# record latency: overall time, average and max latency, tokens, scores
# ====================================================================

def summarize(records, total_seconds):
    questions = [q for r in records for q in r["questions"]]
    if not questions:
        return {"total_seconds": total_seconds, "questions": 0}

    latencies = [q["latency_sec"] for q in questions]
    memory_tokens = sum(r["memory_organization"]["tokens"]["total_tokens"] for r in records)
    question_tokens = sum(q["tokens"]["total_tokens"] for q in questions)

    # average f1 and bleu, overall and per category
    by_category = {}
    for q in questions:
        by_category.setdefault(q["category"], []).append(q)

    def mean(items, key):
        return sum(x[key] for x in items) / len(items)

    return {
        "model": MODEL,
        "questions": len(questions),
        "total_seconds": total_seconds,            # overall time (memory building + answering)
        "avg_latency_sec": sum(latencies) / len(latencies),
        "max_latency_sec": max(latencies),
        "memory_organization_tokens": memory_tokens,
        "question_tokens": question_tokens,        # final prompt + llm response, all questions
        "total_tokens": memory_tokens + question_tokens,
        "avg_question_tokens": question_tokens / len(questions),
        "questions_over_budget": sum(1 for q in questions if q["over_budget_by"] > 0),
        "questions_still_over_budget": sum(1 for q in questions if q["still_over_budget"]),
        "questions_with_llm_error": sum(1 for q in questions if q["error"]),
        "f1": mean(questions, "f1"),
        "bleu1": mean(questions, "bleu1"),
        "by_category": {str(c): {"count": len(v), "f1": mean(v, "f1"), "bleu1": mean(v, "bleu1")}
                        for c, v in sorted(by_category.items(), key=lambda kv: str(kv[0]))},
    }


def save_trajectory(records):
    # keep recording all queries and responses as trajectory.json for our own analysis later
    os.makedirs(OUTPUT_DIR, exist_ok=True)         # create the output folder if missing
    with open(TRAJECTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def save_summary(summary):
    # overall time, latency, tokens, f1 and bleu go in their own file
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


# ====================================================================
# main
# ====================================================================

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="RMM-inspired episodic retrieval experiment")
    parser.add_argument("model", nargs="?", choices=("qwen", "llama"), default="qwen")
    parser.add_argument("--mode", choices=("online", "frozen", "similarity"), default="online")
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-m", type=int, default=5)
    parser.add_argument("--neighbours", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--reward-baseline", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", help="adapter checkpoint; load separately for each conversation")
    parser.add_argument("--limit", type=int, default=None, help="number of conversations; default all")
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--output-dir", default=None)
    options = parser.parse_args(argv)
    if options.candidate_k <= 0 or not 0 < options.top_m <= options.candidate_k or options.neighbours < 0:
        parser.error("require 0 < top-m <= candidate-k and neighbours >= 0")
    if options.limit is not None and options.limit <= 0:
        parser.error("limit must be positive")
    if options.mode == "similarity" and options.checkpoint:
        parser.error("a checkpoint requires online or frozen mode")
    # Validate numeric adapter settings even in the similarity ablation.
    ReflectiveReranker(1, options.learning_rate, options.temperature, options.reward_baseline)
    return options


def main(argv=None):
    global MODEL, DATA_PATH, OUTPUT_DIR, TRAJECTORY_PATH, SUMMARY_PATH
    options = parse_args(argv)
    from sentence_transformers import SentenceTransformer
    MODEL = options.model
    DATA_PATH = options.data_path
    OUTPUT_DIR = os.path.abspath(options.output_dir or os.path.join(ROOT, "output", f"{MODEL}_{options.mode}"))
    TRAJECTORY_PATH = os.path.join(OUTPUT_DIR, f"trajectory_{MODEL}.json")
    SUMMARY_PATH = os.path.join(OUTPUT_DIR, f"summary_{MODEL}.json")
    # All memory dumps belong to this run, including semantic and working memory.
    import working, episodic, semantic
    for module in (working, episodic, semantic):
        module.MEMORY_DIR = os.path.join(OUTPUT_DIR, "memory")
        module.SAVE_PATH = os.path.join(module.MEMORY_DIR, module.__name__ + ".json")
    # initialize model in prompt.py (one model per run, it never switches)
    init_llm(MODEL)
    encoder = SentenceTransformer("all-MiniLM-L6-v2")

    # get locomo dataset
    data = load_locomo()

    records = []
    run_start = time.perf_counter()
    for index, sample in enumerate(data[:options.limit]):
        options.sample_index = index
        print(f"conversation {sample['sample_id']}")
        records.append(process_conversation(sample, encoder, options))
        # saved after every conversation, so a crash does not lose the finished ones
        save_trajectory(records)

    summary = summarize(records, time.perf_counter() - run_start)
    summary["retrieval_config"] = {key: value for key, value in vars(options).items() if key != "sample_index"}
    summary["reflection_updates"] = sum(q["reflection"]["updated"] for r in records for q in r["questions"])
    summary["question_llm_calls"] = sum(q["tokens"]["calls"] for r in records for q in r["questions"])
    save_summary(summary)                          # written once, at the end
    print(json.dumps(summary, indent=2))


# try later: external llm evaluator - gets question, ground truth and our llm answer
# (but is not told which answer is llms)
# it scores both answers


if __name__ == "__main__":
    main()
