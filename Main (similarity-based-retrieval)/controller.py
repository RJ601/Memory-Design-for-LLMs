# controller.py
import json
import os
import re
import string
import sys
import time
from collections import Counter

from sentence_transformers import SentenceTransformer            # pip install sentence-transformers
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction   # pip install nltk

from working import WorkingMemory
from episodic import EpisodicMemory
from semantic import SemanticMemory
from prompts import (
    init_llm, get_context_window, get_max_output,                # model setup and its limits
    get_usage, reset_usage,                                      # token counters
    system_message, build_messages, chat_completion,             # building and sending the final prompt
    prompt_answer_question,                                      # wraps a question so the answer is short
    LLMError,                                                    # raised when the llm gave no valid reply
)

# ====================================================================
# settings
# ====================================================================

# which model to test: "qwen" or "llama". Run one at a time, e.g. python controller.py llama
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen"

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "data", "locomo10.json")          # locomo dataset, in the data folder of the root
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
    tokens = estimate_tokens(build_messages(system_msg, query, working, retrieved_semantic, retrieved_episodic))

    # if not, record the disrepency
    over_by = max(0, tokens - budget)

    # remove oldest working memory until we are under context window, record how much had to be removed
    # (only removed from this prompt, the packets stay in working memory)
    removed = 0
    while tokens > budget and working:
        working.pop(0)                             # oldest packet is first
        removed += 1
        tokens = estimate_tokens(build_messages(system_msg, query, working, retrieved_semantic, retrieved_episodic))
    still_over = tokens > budget                   # True = even with no working memory it does not fit

    # send query to llm in prompts.py
    # get response to question (returned exactly as the model wrote it, no validation)
    error = None
    try:
        prediction = chat_completion(system_msg, query, working, retrieved_semantic, retrieved_episodic)
    except LLMError as e:
        prediction, error = "", str(e)

    # record latency per response
    latency = time.perf_counter() - start
    # record num of tokens used per response
    usage = get_usage()

    return prediction, {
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

def count_characters(conversation):
    # total characters of the raw dialogue text in one locomo conversation:
    # the "text" of every turn in every session. Speaker names, dates and the
    # "(date) Name:" prefixes that create_packets adds are NOT counted, so the
    # number only depends on the dataset and stays the same for every architecture
    total = 0
    for key, value in conversation.items():
        # real sessions are keys like "session_3" (their value is a list of turns);
        # "session_3_date_time" is a string, so the regex skips it
        if re.fullmatch(r"session_\d+", key):
            for turn in value:
                total += len(turn.get("text", ""))
    return total

def process_conversation(sample, encoder):
    # each conversation gets its own fresh memory
    wm = WorkingMemory()
    em = EpisodicMemory(encoder)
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

    return {"sample_id": sample["sample_id"],
            "memory_organization": log,
            "questions": questions,
            # characters of this conversation, summed up in summarize()
            "characters": count_characters(sample["conversation"])}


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

    # total characters of ONLY the conversations that were actually processed
    # (main() currently breaks after the first one, so this follows automatically)
    total_chars = sum(r["characters"] for r in records)
    total_tokens = memory_tokens + question_tokens

    def per_10k(tokens):
        # tokens per 10,000 characters of conversation
        return tokens / total_chars * 10000

    return {
        "model": MODEL,
        "questions": len(questions),
        "total_characters": total_chars,
        "total_seconds": total_seconds,            # overall time (memory building + answering)
        "avg_latency_sec": sum(latencies) / len(latencies),
        "max_latency_sec": max(latencies),
        "memory_organization_tokens": memory_tokens,
        "question_tokens": question_tokens,        # final prompt + llm response, all questions
        "total_tokens": memory_tokens + question_tokens,
        "avg_question_tokens": question_tokens / len(questions),
        "memory_organization_tokens_per_10k_chars": per_10k(memory_tokens),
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

def main():
    # initialize model in prompt.py (one model per run, it never switches)
    init_llm(MODEL)
    encoder = SentenceTransformer("all-MiniLM-L6-v2")

    # get locomo dataset
    data = load_locomo()

    records = []
    run_start = time.perf_counter()
    for sample in data:
        print(f"conversation {sample['sample_id']}")
        records.append(process_conversation(sample, encoder))
        # saved after every conversation, so a crash does not lose the finished ones
        save_trajectory(records)
        break # only  work for first conversation

    summary = summarize(records, time.perf_counter() - run_start)
    save_summary(summary)                          # written once, at the end
    print(json.dumps(summary, indent=2))


# try later: external llm evaluator - gets question, ground truth and our llm answer
# (but is not told which answer is llms)
# it scores both answers


if __name__ == "__main__":
    main()