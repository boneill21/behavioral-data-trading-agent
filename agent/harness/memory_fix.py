"""
Give every FinAgent memory entry its own key. Installed by main.py.

`finagent/memory/basic_memory.py::BasicMemory.add` keys each entry by the
current time to the second, `time.strftime("%Y-%m-%d-%H:%M:%S")`. Two entries
added in the same second therefore share a key: the second overwrites the
first in `memory.json`, while both vectors stay in the FAISS index pointing at
the one survivor. The market-intelligence step adds one entry per news item in
a tight loop, so with more than one item per step every item but the last in a
burst is lost, and retrieval returns that survivor several times over.

With one placeholder item per day this never showed. A real news feed, or the
weekly bars this study uses (a week's items in one step), trips it on every
step: an offline weekly run kept 12 of 57 market-intelligence memories.

This version keeps the same time prefix, so keys still sort in the order the
entries were added, and appends a sequence number unique within the store.
Everything else about `add` is unchanged. finagent/ is not edited.
"""

from __future__ import annotations

import time

from finagent.memory.basic_memory import BasicMemory


def add(self, data, embedding_key, **kwargs) -> None:
    stamp = time.strftime("%Y-%m-%d-%H:%M:%S", time.localtime())
    n = len(self.memory)
    name = f"{stamp}-{n:06d}"
    while name in self.memory:  # only after a reload whose keys share this second
        n += 1
        name = f"{stamp}-{n:06d}"
    self.memory[name] = data

    assert embedding_key in data, f"embedding_key {embedding_key} not in data"
    self.vectorstore.add_embeddings([name], [data[embedding_key]])


def install() -> None:
    BasicMemory.add = add
