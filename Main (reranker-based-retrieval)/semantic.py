# semantic.py
import numpy as np
from datetime import datetime
import json
import os

# calls the llm, validates the reply and returns clean python data
from prompts import (
    extract_user_profile,           
    extract_user_traits_and_data,    
    extract_agent_traits,           
    merge_user_traits,               
    merge_user_data,                
    merge_agent_traits,              
)

MEMORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "memory")                              # folder where all memory files live
SAVE_PATH = f"{MEMORY_DIR}/semantic.json"


class SemanticMemory:
    TOP_K = 10                                     # how many traits / data / agent traits retrieve returns

    def __init__(self, encoder,
                 max_user_traits_chars = 1000,
                 max_user_data_chars = 1500,
                 max_agent_traits_chars = 1000):
        self.encoder = encoder                     # SentenceTransformer object, loaded once in controller.py

        # character limit on user traits
        self.max_user_traits_chars = max_user_traits_chars
        # character limit on user data
        self.max_user_data_chars = max_user_data_chars
        # character limit on agent traits
        self.max_agent_traits_chars = max_agent_traits_chars

        # static traits of the user (age, gender etc), stored as {"age": "21", ...}
        self.user_profile = {}
        # each of these three is a list of {"text": str, "embedding": list of floats}
        self.user_traits = []
        self.user_data = []
        self.agent_traits = []
        self.last_updated = None                   # timestamp of the last time this memory changed

    # ---------- small helpers ----------

    def _embed(self, text):
        # one embedding for one piece of text (a trait or a fact)
        return [float(x) for x in self.encoder.encode([text], convert_to_numpy=True)[0]]   # numpy floats can't go into json

    def _cosine(self, a, b):
        a, b = np.array(a), np.array(b)
        # length (norm) of each vector
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        # a zero vector has no direction, so similarity is undefined; treat it as 0
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def _texts(self, items):
        # the merge functions work on plain strings, so strip the embeddings off
        return [item["text"] for item in items]

    def _to_items(self, texts):
        # turn plain strings back into stored items, one embedding per string
        return [{"text": t, "embedding": self._embed(t)} for t in texts]

    # user profile generate/update - any static traits (age, gender etc)
    def update_user_profile(self, packets):
        if not packets:                            # nothing to learn from
            return
        # the llm gets the old profile and the packets and returns the updated profile
        self.user_profile = extract_user_profile(self.user_profile, packets)
        self.last_updated = datetime.now().isoformat()
        self.save()

    # generate user traits and data - takes upcoming packets from mtm
    def generate_user_traits_and_data(self, packets):
        if not packets:                            # nothing to learn from
            return

        # generates, using llm prompt, user traits and data
        new_traits, new_data = extract_user_traits_and_data(packets)

        # incase of contradictions while merging, keep new information (try later: priority)
        # (this rule is not handled here, it is written inside the merge prompts in prompts.py)

        # merge new and old user traits
        merged_traits = merge_user_traits(
            self._texts(self.user_traits), new_traits, self.max_user_traits_chars)

        # merge old and new user data
        merged_data = merge_user_data(
            self._texts(self.user_data), new_data, self.max_user_data_chars)

        # call generate agent traits on the packets
        new_agent_traits = self.generate_agent_traits(packets)

        # merge new and old agent traits
        merged_agent_traits = merge_agent_traits(
            self._texts(self.agent_traits), new_agent_traits, self.max_agent_traits_chars)

        # get embeddings using text encoder (one per trait / fact, used by retrieve)
        self.user_traits = self._to_items(merged_traits)
        self.user_data = self._to_items(merged_data)
        self.agent_traits = self._to_items(merged_agent_traits)

        # last updated timestamp and save memory
        self.last_updated = datetime.now().isoformat()
        self.save()

    # generate agent traits using packets
    def generate_agent_traits(self, packets):
        # returns a list of strings, nothing is stored here (the caller merges and stores)
        return extract_agent_traits(packets)

    # retrieve - all of user profile, top 10 traits, top 10 data/facts, top 10 traits of agent based on embedding similarity
    def retrieve(self, query):
        q_emb = self._embed(query)                 # embedding of the query

        def top_k(items):
            # sort items by cosine similarity with the query, keep the best TOP_K texts
            ranked = sorted(items, key=lambda it: self._cosine(q_emb, it["embedding"]), reverse=True)
            return [it["text"] for it in ranked[:self.TOP_K]]

        return {
            "user_profile": dict(self.user_profile),   # all of it, no filtering
            "user_traits": top_k(self.user_traits),
            "user_data": top_k(self.user_data),
            "agent_traits": top_k(self.agent_traits),
        }

    # save
    def save(self):
        os.makedirs(MEMORY_DIR, exist_ok=True)     # create the memory folder if missing
        data = {
            "user_profile": self.user_profile,
            "user_traits": self.user_traits,
            "user_data": self.user_data,
            "agent_traits": self.agent_traits,
            "last_updated": self.last_updated,
        }
        with open(SAVE_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    # load
    def load(self):
        if not os.path.exists(SAVE_PATH):          # nothing saved yet, start empty
            return
        with open(SAVE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.user_profile = data["user_profile"]
        self.user_traits = data["user_traits"]
        self.user_data = data["user_data"]
        self.agent_traits = data["agent_traits"]
        self.last_updated = data["last_updated"]