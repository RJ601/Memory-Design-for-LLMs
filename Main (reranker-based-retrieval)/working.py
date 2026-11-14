# working.py
import json
import math
import os
from datetime import datetime

MEMORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "memory")                              # folder where all memory files live
SAVE_PATH = os.path.join(MEMORY_DIR, "working.json")

class WorkingMemory:
    # later try: get context window from main.py to calculate threshhold:
    # qwen2.5 threshhold = (32768-8192)*0.8 - 20% space is for retrieved stuff
    # llama3.2 thresshold = (131072-4096-margin)*0.8

    def __init__(self, capacity = 10):
        # main.py passes the model's context window, and the tokens to keep aside
        # (qwen: 8192, llama: 4096 + margin)
        self.capacity = capacity
        self.fifo_queue = []                       # oldest packet first, newest last

    # add packet(query, response, timestamp when we add it)
    def add_packet(self, query, response):
        packet = {
            "query": query,
            "response": response,
            "timestamp": datetime.now().isoformat(),   # time the packet is added
        }
        self.fifo_queue.append(packet)             # newest goes at the end

    # retrieve - all packets sent
    def retrieve(self):
        return list(self.fifo_queue)               # copy, so callers can't change our queue

    # is_full
    # compare fifo queue against capacity
    def is_full(self):
        return len(self.fifo_queue) > self.capacity      # True means evict is needed

    # evict (amount = 0.25) get 25% of fifo queue - oldest msgs, send to episodic
    # and then remove from working mem
    def evict(self, amount=0.25):
        count = math.ceil(len(self.fifo_queue) * amount)   # 25% by number of packets, rounded up
        evicted = self.fifo_queue[:count]          # oldest packets are at the front
        self.fifo_queue = self.fifo_queue[count:]  # remove them from working memory
        return evicted                             # controller sends these to episodic

    # save - json
    def save(self):
        os.makedirs(MEMORY_DIR, exist_ok=True)     # create the memory folder if missing
        with open(SAVE_PATH, "w", encoding="utf-8") as f:
            json.dump(self.fifo_queue, f, indent=2)

    # load - json file load for continuation
    def load(self):
        if not os.path.exists(SAVE_PATH):          # nothing saved yet, start empty
            self.fifo_queue = []
            return
        with open(SAVE_PATH, "r", encoding="utf-8") as f:
            self.fifo_queue = json.load(f)
