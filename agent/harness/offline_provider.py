"""
A stand-in model for offline tests of the run machinery. Never for results.

Selected only by `provider.type=OfflineTestProvider`; registered on import
(main.py imports this module). It makes no network calls:

- create_completion() answers each FinAgent step by echoing the XML skeleton
  that step's own prompt asks for. The decision's target exposure is a hash of
  the whole text prompt, so any difference in what the agent was shown
  (memories retrieved, past records, portfolio) changes later actions. That
  is what makes it useful for checking that a resumed run continues exactly
  where an uninterrupted one would have been.
- embed_query() returns a deterministic vector from the text's hash.
- fail_on_decision=N raises on the N-th decision call in this process, to
  simulate a crash partway through a run.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from finagent.registry import PROVIDER

ACTIONS = ("0", "25", "50", "75", "100")


@PROVIDER.register_module(force=True)
class OfflineTestProvider:

    def __init__(self, provider_cfg_path=None, seed: int | None = 0, temperature: float = 1.0,
                 embedding_dim: int = 16, fail_on_decision: int | None = None,
                 **real_provider_settings) -> None:  # the config's Rocco keys; unused
        self.seed, self.temperature = seed, temperature
        self.embedding_dim = embedding_dim
        self.fail_on_decision = fail_on_decision
        self.decisions = 0

    def get_embedding_dim(self) -> int:
        return self.embedding_dim

    def embed_query(self, text: str) -> list[float]:
        digest = hashlib.sha256(str(text).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        return rng.standard_normal(self.embedding_dim).astype("float32").tolist()

    def embed_documents(self, texts, chunk_size=None) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def create_completion(self, messages, model=None, temperature=None, seed=None, max_tokens=4096):
        text = "".join(
            m["content"] if isinstance(m["content"], str)
            else "".join(part.get("text", "") for part in m["content"])
            for m in messages)
        start, end = text.rfind("<output>"), text.rfind("</output>")
        if start < 0 or end < start:
            raise ValueError("OfflineTestProvider: prompt has no <output> skeleton to answer")
        answer = text[start:end + len("</output>")]
        if 'name="action"' in answer:
            self.decisions += 1
            if self.fail_on_decision is not None and self.decisions == self.fail_on_decision:
                raise RuntimeError(f"OfflineTestProvider: simulated crash at decision {self.decisions}")
            pick = ACTIONS[int(hashlib.sha256(text.encode()).hexdigest(), 16) % len(ACTIONS)]
            answer = re.sub(r'(<string name="action">)[^<]*(</string>)', rf"\g<1>{pick}\g<2>", answer)
        return answer, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
