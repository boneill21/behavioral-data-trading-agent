"""
OpenAIProvider with the sampling seed and temperature taken from the config.

`finagent/provider/provider.py::create_completion` defaults to temperature=1.0
and seed=42, and no FinAgent caller overrides either. So every call in every
run asks OpenAI for the same seed. That did not matter while each repeat
trained its own memory. It does once the repeats of an arm share one training
run (harness/run_arm.py): with identical memory and an identical seed, the
repeats can come out near-identical, and the bootstrap would then read LLM
variability as close to zero.

This subclass keeps everything else and sets both per run:

    provider = dict(type="SeededOpenAIProvider",
                    provider_cfg_path="configs/openai_config.json",
                    seed=42, temperature=1.0)

`run_arm.py` passes `provider.seed=<k>` for repeat k. temperature=1.0 is the
released default; InvestorBench's 0.6 is a separate protocol decision.

Registered on import; main.py imports this module. finagent/ is not edited.
"""

from __future__ import annotations

from finagent.provider.provider import OpenAIProvider
from finagent.registry import PROVIDER


@PROVIDER.register_module(force=True)
class SeededOpenAIProvider(OpenAIProvider):

    def __init__(self, provider_cfg_path, seed: int | None = 42, temperature: float = 1.0) -> None:
        super().__init__(provider_cfg_path)
        self.seed = seed
        self.temperature = temperature

    def create_completion(self, messages, model=None, temperature=None, seed=None, max_tokens=4096):
        # Callers never pass temperature or seed; the config decides both.
        return super().create_completion(messages, model=model, temperature=self.temperature,
                                         seed=self.seed, max_tokens=max_tokens)
