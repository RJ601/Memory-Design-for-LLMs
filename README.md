# Memory-Design-for-LLMs
Hierarchal memory architecture with interconnected memory nodes for information organization

A memory system for LLM conversational agents, evaluated on the LoCoMo dataset. Working memory holds the latest dialogues, episodic memory stores them as an interconnected network of nodes, and semantic memory stores abstracted facts about the user and the agent.

## Architecture

| Tier | File | What it does |
|---|---|---|
| Working memory | `working.py` | FIFO queue of recent (query, response) packets. When it exceeds capacity, the oldest 25% are evicted to episodic memory. |
| Episodic memory | `episodic.py` | Each packet becomes a node (LLM-generated keywords, tags, context, plus an embedding of keywords and tags). Similar nodes are linked or merged using cosine similarity only. Lowest-heat nodes are evicted when capacity is reached. |
| Semantic memory | `semantic.py` | Static user profile, user traits, user data and agent traits. Built by the LLM from packets that leave working memory, and merged with the existing content. |

Supporting files:

- `prompts.py`: all LLM prompts, the Ollama call with retries and validation, token counting, and the final prompt builder.
- `controller.py`: loads LoCoMo, builds packets, runs ingestion and question answering, computes F1 and BLEU-1, saves results.

## Flow

1. Each dialogue turn pair is added to working memory.
2. When working memory is full, the oldest packets go to episodic memory, and then to semantic memory.
3. For each question, the system retrieves:
   - the full user profile and the top 10 traits, data and agent traits (semantic),
   - the top 8 nodes by cosine similarity plus up to 3 linked neighbours each (episodic),
   - all packets currently in working memory.
4. The prompt is checked against the context budget (context window minus max output). If it is too long, the oldest working-memory packets are dropped from that prompt only.
5. The LLM answers, and the answer is scored.

Linking and retrieval use embeddings only, with no LLM calls. Node creation and semantic memory updates still use the LLM.
