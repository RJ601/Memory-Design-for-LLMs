# episodic.py
import json
import numpy as np
from datetime import datetime
import heapq
import math
import os
from prompts import generate_node_info            # your node-creation prompt (content is added at the end)

MEMORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "memory")
SAVE_PATH = f"{MEMORY_DIR}/episodic.json"


class EpisodicMemory:
    # max combined packet length in a node (lest a single packet is too long, leave that as is)
    MAX_KEYWORDS = 5
    MAX_TAGS = 3

    # max nodes/capacity of episodic memory
    def __init__(self, encoder, max_packet_chars_combined = 1000, capacity = 100,
                 reranker=None, candidate_k=20, top_m=5, neighbours=3, training=False):
        if candidate_k <= 0 or top_m <= 0 or top_m > candidate_k or neighbours < 0:
            raise ValueError("require 0 < top_m <= candidate_k and neighbours >= 0")
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.top_m = top_m
        self.neighbours = neighbours
        self.training = training
        self.last_selection = None
        self.last_retrieval = {}
        self.encoder = encoder                     # SentenceTransformer object, loaded once in controller.py
        self.max_packet_length = max_packet_chars_combined # max combined packet length (in characters) in a node
        self.capacity = capacity                   # max number of nodes
        self.nodes = {}                            # node id -> node dict
        self.heap = []                                 # min-heap of (heat_score, node id)

    # create node of upcoming memory packets in batches:
    def create_node(self, packet):
        # ask the LLM for keywords, tags and context of this packet
        content = f"User: {packet['query']}\nAI: {packet['response']}"
        info = generate_node_info(content)

        keywords = info["keywords"][: self.MAX_KEYWORDS]   # keep at most 5 keywords
        tags = info["tags"][: self.MAX_TAGS]               # keep at most 3 tags
        now = datetime.now().isoformat()

        return {
            "id": self._free_id(),                 # smallest unused id
            "packets": [packet],                   # a new node starts with one packet
            "keywords": keywords,
            "topic_tags": tags,
            "context": info["context"],
            "embedding": self._embed(keywords, tags),
            "retrieval_count": 0,
            "last_accessed": now,
            "last_updated": now,
            "created_at": now,
            "analyzed": False,                     # not yet synthesized into ltm
            "heat_score": 0.0,                     # calculated in Part 2
            "related_node_ids": [],
        }

    def _free_id(self):
        # ids freed by evict become available again, so pick the smallest unused one
        i = 0
        while i in self.nodes:
            i += 1
        return i

    def _embed(self, keywords, tags):
        # one embedding built from the keywords and topic tags of the node
        text = ", ".join(keywords + tags)
        return [float(x) for x in self.encoder.encode([text], convert_to_numpy=True)[0]]   # float() so json can save it

    # similarity - cosine similarity of each node with every other
    def _cosine(self, a, b):
        a, b = np.array(a), np.array(b)
        # length (norm) of each vector
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        # a zero vector has no direction, so similarity is undefined; treat it as 0 (not similar to anything)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def _packets_length(self, node):
        # combined length (characters) of all packets in a node
        return sum(len(p["query"]) + len(p["response"]) for p in node["packets"])

    # merge nodes (redundant keywords, tags remove)
    def _merge(self, keep, absorbed):
        keep["packets"] += absorbed["packets"]
        # dict.fromkeys removes duplicates and keeps the order
        keep["keywords"] = list(dict.fromkeys(keep["keywords"] + absorbed["keywords"]))[: self.MAX_KEYWORDS]
        keep["topic_tags"] = list(dict.fromkeys(keep["topic_tags"] + absorbed["topic_tags"]))[: self.MAX_TAGS]
        keep["embedding"] = self._embed(keep["keywords"], keep["topic_tags"])   # keywords changed, so re-embed
        keep["analyzed"] = keep["analyzed"] and absorbed["analyzed"]            # any unanalyzed packet means unanalyzed
        keep["last_updated"] = datetime.now().isoformat()

    def link_or_merge(self, new_node):
        # cosine similarity of the new node with every node already in memory
        sims = {oid: self._cosine(new_node["embedding"], o["embedding"])
                for oid, o in self.nodes.items()}

        # first pass: merge check, so no links are made to a node that disappears
        for oid, sim in sims.items():
            #   if similarity > 90%
            if sim > 0.90:
                other = self.nodes[oid]
                # if combined length of packets of both < max packet length of all packets currently in episodic memory
                combined = self._packets_length(new_node) + self._packets_length(other)
                if combined < self.max_packet_length:
                    # merge nodes (redundant keywords, tags remove)
                    self._merge(other, new_node)   # new node is absorbed into the existing one
                    return other                   # new node no longer exists on its own

        # second pass: no merge happened, so link
        for oid, sim in sims.items():
            #   if similarity > 40%
            if sim > 0.40:
                other = self.nodes[oid]
                # reciprocal link: each node references the other
                if oid not in new_node["related_node_ids"]:
                    new_node["related_node_ids"].append(oid)
                if new_node["id"] not in other["related_node_ids"]:
                    other["related_node_ids"].append(new_node["id"])
        return new_node

    # try later: evolution of memory using new nodes - a-mem

    # heat score calculation of node when node added and everytime it is retrieved or updated for links
    def _heat(self, node):
        # days since the node was last accessed
        last = datetime.fromisoformat(node["last_accessed"])
        days = (datetime.now() - last).days
        # retrieval count*1 + (1/(days+1))*1 + number of packets*0.5
        return node["retrieval_count"] * 1 + (1 / (days + 1)) * 1 + len(node["packets"]) * 0.5

    # heap of nodes based on heat score
    def _rebuild_heap(self):
        for node in self.nodes.values():
            node["heat_score"] = self._heat(node)          # refresh every heat score
        self.heap = [(n["heat_score"], n["id"]) for n in self.nodes.values()]
        heapq.heapify(self.heap)                           # lowest heat score ends up on top

    # add node
    #   create node, similarity and links, heat score
    def add_node(self, packet):
        # nodes evicted to make room; the controller synthesizes these into LTM
        evicted = []

        # make room BEFORE creating the node, so the new node (lowest heat) can't be the one evicted
        if self.is_full():
            evicted = self.evict()

        new_node = self.create_node(packet)                # created after evict, so _free_id can reuse freed ids
        result = self.link_or_merge(new_node)              # either a merged node or the new node
        self.nodes[result["id"]] = result                  # no-op if it was merged into an existing node
        self._rebuild_heap()                               # heat scores change because of links/merge

        return result, evicted                                 # return the node itself, not just its id

    def add_nodes(self, packets):
        nodes = []                                         # nodes holding the new packets
        evicted = []                                       # everything evicted while adding this batch
        for p in packets:
            node, ev = self.add_node(p)
            nodes.append(node)
            evicted += ev

        new_nodes = []
        seen = set()                                       # object ids already added (a merge can put several packets in one node)
        for n in nodes:
            # keep the node only if it is still in memory under this exact id (not evicted, id not reused by another node)
            if self.nodes.get(n["id"]) is n and id(n) not in seen:
                seen.add(id(n))
                new_nodes.append(n)

        return new_nodes, evicted

    def retrieve(self, query):
        """Shortlist nodes by cosine plus linked neighbours, then select Top-M.

        Neighbours expand the Top-K seed set before reranking. They compete for
        the same final budget rather than bypassing the reranker. Only selected
        nodes have their heat updated. Returned packets carry prompt-local IDs.
        """
        self.last_selection = None
        self.last_retrieval = {"candidate_node_ids": [], "selected_node_ids": [], "scores": []}
        if not self.nodes:
            return []
        q_emb = self.encoder.encode([query], convert_to_numpy=True)[0]
        sims = {nid: self._cosine(q_emb, n["embedding"]) for nid, n in self.nodes.items()}
        seeds = sorted(sims, key=sims.get, reverse=True)[:self.candidate_k]
        candidates = list(seeds)
        for nid in seeds:
            linked = [r for r in self.nodes[nid]["related_node_ids"]
                      if r in self.nodes and r not in seeds]
            for neighbour in sorted(linked, key=sims.get, reverse=True)[:self.neighbours]:
                if neighbour not in candidates:
                    candidates.append(neighbour)
        if self.reranker is not None:
            embeddings = [self.nodes[nid]["embedding"] for nid in candidates]
            self.last_selection = self.reranker.select(q_emb, embeddings, self.top_m, self.training)
            chosen = [candidates[i] for i in self.last_selection.indices]
            scores = self.last_selection.scores
        else:
            chosen = sorted(candidates, key=sims.get, reverse=True)[:self.top_m]
            scores = [sims[nid] for nid in candidates]
        self.last_retrieval = {"candidate_node_ids": candidates, "selected_node_ids": chosen,
                               "scores": scores, "training": self.training}
        now = datetime.now().isoformat()
        packets = []
        for position, nid in enumerate(chosen):
            node = self.nodes[nid]
            node["retrieval_count"] += 1
            node["last_accessed"] = now
            # A citation names a whole node even if it contains multiple packets.
            packets.extend({**p, "memory_id": f"E{position + 1}"} for p in node["packets"])
        self._rebuild_heap()
        return packets

    def reflect(self, citations):
        if self.reranker is None or not self.training or self.last_selection is None:
            return {"updated": False, "rewards": [], "loss": 0.0}
        positions = {i for i in range(len(self.last_selection.indices)) if f"E{i + 1}" in citations}
        result = self.reranker.update(self.last_selection, positions)
        self.last_selection = None
        return result

    # is_full - max node capacity reached
    def is_full(self):
        return len(self.nodes) >= self.capacity

    # evict - remove 25% of nodes with least heat score when capacity reached
    def evict(self, amount=0.25):
        count = math.ceil(len(self.nodes) * amount)
        # the heap has the lowest heat scores first
        evict_ids = [heapq.heappop(self.heap)[1] for _ in range(count)]
        evicted = [self.nodes[i] for i in evict_ids]

        # remove from any references and make id available again
        for i in evict_ids:
            del self.nodes[i]                              # deleting the node frees its id for _free_id
        for node in self.nodes.values():
            node["related_node_ids"] = [r for r in node["related_node_ids"] if r not in evict_ids]

        self._rebuild_heap()                               # rebuild heap without the evicted nodes
        return evicted

    # save - json
    def save(self):
        os.makedirs(MEMORY_DIR, exist_ok=True)             # create the memory folder if missing
        data = {}
        for nid, node in self.nodes.items():
            node = dict(node)
            node["embedding"] = [float(x) for x in node["embedding"]]   # numpy floats can't go into json
            data[str(nid)] = node                          # json keys must be strings
        with open(SAVE_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    # load - json file load for continuation
    def load(self):
        if not os.path.exists(SAVE_PATH):                  # nothing saved yet, start empty
            self.nodes = {}
            self.heap = []
            return
        with open(SAVE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.nodes = {int(nid): node for nid, node in data.items()}   # keys back to int
        self._rebuild_heap()
