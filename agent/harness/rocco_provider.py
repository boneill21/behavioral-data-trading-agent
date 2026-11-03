"""
Chat with Qwen on Rocco, or with a model on OpenRouter; embed with OpenAI.

    provider = dict(type="RoccoProvider", embedding_cfg_path="configs/openai_config.json",
                    backend="rocco", base_url="http://127.0.0.1:18000/v1", model="rocco",
                    served_file="Qwen3.8-27B-UD-Q4_K_M.gguf",
                    reasoning_effort="xhigh", seed=42, temperature=1.0,
                    top_p=0.95, top_k=20, min_p=0.0, max_tokens=16384)

The configs choose between the two routes with `route` (see `routes` there).

Registered on import; main.py imports this module. finagent/ is not edited.

Chat (all five FinAgent stages). The request matches the workbench's verified
Rocco call (workbench/starter/finagent_rocco.py::request_decision) except for
sampling: thinking is switched on through `chat_template_kwargs`, and instead
of the workbench's temperature 0 / seed 42 it uses Qwen's recommended thinking
sampling with the repeat's seed (run_arm.py sets provider.seed=k).

- Only the final answer goes back to FinAgent. The model's thinking arrives
  separately (the server's reasoning parser) or inline before </think>; either way
  it is kept out of the XML FinAgent parses, and saved in the receipts.
- A response counts only if it finished (finish_reason "stop"), has a non-empty
  answer, and shows thinking. Otherwise it is asked again, up to
  `incomplete_tries` times, then the run stops. The check never looks at the
  answer's content, so it cannot steer decisions.
- Every request for the same messages gets a different seed, derived from the
  run's seed, a hash of the messages and how many times they were asked. With
  a fixed seed a re-ask would return the same truncated answer, and so would
  FinAgent's own KeyError retries of a malformed one.
- Upstream FinAgent never passes max_tokens (4096 by default), which thinking
  alone can use up; this uses `max_tokens`, counting thinking.
- Connection failures, timeouts, 429 and 5xx are retried every `retry_interval`
  seconds for up to `outage_seconds`, then the run stops; run_arm.py resumes it
  from the newest checkpoint. A 400, or llama.cpp's 500 for an image it cannot
  take, stops it at once.
- Stage configs name the model; any name but `model` is refused, so a stage
  still pinned to an upstream GPT model fails on its first call.
- A sampling setting of None is not sent. top_k and min_p are extensions that,
  for example, Gemini on OpenRouter does not take.

What Rocco serves (llama.cpp). The server calls every model "rocco", so the name
cannot show which weights answered, and they have changed before. Before every
request this reads the server's /props and stops the run if the model file is
not `served_file`, or if `require_vision` is set and no vision file is loaded:
both reflection stages send charts. Text-only callers (the cutoff probe) clear
require_vision. An unreachable /props is treated as an outage.

OpenRouter (backend="openrouter", key OPENROUTER_API_KEY): the URL is fixed,
thinking is requested as `reasoning` with exclude=False, and routing may not
fall back to a provider that ignores a parameter. start_receipts() reads the
model's catalog entry and refuses to start unless it lists every parameter
sent, the reasoning effort, image input (both reflection stages send charts)
and room for max_tokens. Thinking may come back as text, as reasoning_details
or only as a reasoning-token count; any of the three counts.

Embeddings stay on OpenAI as upstream (the embedding config's emb_model), because
Rocco serves no embedding model. The client is pinned to api.openai.com so an
OPENAI_BASE_URL meant for Rocco cannot redirect it.

Receipts: main.py calls start_receipts(run folder). Each run folder then gets
calls.jsonl: a "start" line with these settings and what the server reports
(/v1/models, /props), then one line per request with the stage, seed, finish
reason, token usage, time taken, answer and thinking.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from openai import (APIConnectionError, APITimeoutError, InternalServerError, OpenAI,
                    RateLimitError)

from finagent.provider.provider import OpenAIProvider
from finagent.registry import PROVIDER

OPENAI_URL = "https://api.openai.com/v1"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError,
             requests.RequestException)
PROPS_RECORDED = ("model_path", "model_alias", "model_ftype", "build_info", "modalities",
                  "total_slots", "chat_template_caps", "default_generation_settings")


class IncompleteResponse(RuntimeError):
    """The model kept returning answers that were cut off, empty, or without thinking."""


@PROVIDER.register_module(force=True)
class RoccoProvider(OpenAIProvider):

    def __init__(self, embedding_cfg_path, base_url: str = "http://127.0.0.1:18000/v1",
                 model: str = "rocco", backend: str = "rocco", served_file: str | None = None,
                 require_vision: bool = True, reasoning_effort: str = "xhigh",
                 seed: int | None = 42, temperature: float = 1.0, top_p: float = 0.95,
                 top_k: int | None = 20, min_p: float | None = 0.0, max_tokens: int = 16384,
                 timeout: float = 1200.0, incomplete_tries: int = 3,
                 outage_seconds: float = 1800.0, retry_interval: float = 30.0) -> None:
        super().__init__(embedding_cfg_path)
        self.client = OpenAI(api_key=os.getenv(self.provider_cfg["key_var"]), base_url=OPENAI_URL)

        if backend == "rocco":
            key = os.getenv("OA_OPENAI_KEY") or "local"  # placeholder; SSH provides access
        elif backend == "openrouter":
            base_url, key = OPENROUTER_URL, os.getenv("OPENROUTER_API_KEY", "").strip()
            if not key:
                raise ValueError("backend='openrouter' needs OPENROUTER_API_KEY in .env")
        else:
            raise ValueError(f"backend must be 'rocco' or 'openrouter', not {backend!r}")
        # No SDK retries: outages are retried below, where they are logged.
        self.chat = OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=0)

        self.base_url, self.model, self.backend = base_url, model, backend
        self.served_file, self.require_vision = served_file, require_vision
        self.reasoning_effort, self.seed = reasoning_effort, seed
        self.temperature, self.top_p, self.top_k, self.min_p = temperature, top_p, top_k, min_p
        self.max_tokens, self.timeout = max_tokens, timeout
        self.incomplete_tries = incomplete_tries
        self.outage_seconds, self.retry_interval = outage_seconds, retry_interval
        self.asked: dict[str, int] = {}
        self.receipt_path: Path | None = None

    def settings(self) -> dict:
        return {k: getattr(self, k) for k in (
            "backend", "base_url", "model", "served_file", "require_vision",
            "reasoning_effort", "seed", "temperature", "top_p",
            "top_k", "min_p", "max_tokens", "timeout", "incomplete_tries", "outage_seconds",
            "retry_interval")} | {"embedding_model": self.embedding_model}

    # ---- receipts -----------------------------------------------------------

    def start_receipts(self, run_dir) -> None:
        """Append to <run_dir>/calls.jsonl from now on; record the settings and the server."""
        self.receipt_path = Path(run_dir) / "calls.jsonl"
        server = self.server_info()
        self.log({"event": "start", "settings": self.settings(),
                  "server": {k: v for k, v in server.items() if k != "raw_props"}})
        served = [m.get("id") for m in server.get("models", [])]
        if self.backend == "rocco" and served and self.model not in served:
            raise ValueError(f"Rocco serves {served}, not {self.model!r}; fix provider.model")
        if self.backend == "rocco" and "raw_props" in server:
            self.verify_served(server.pop("raw_props"))
        if self.backend == "openrouter" and "models_error" not in server:
            if not served:
                raise ValueError(f"{self.model!r} is not in the OpenRouter catalog")
            check_card(server["models"][0], self.request_body([], seed=self.seed),
                       self.reasoning_effort, self.max_tokens)

    def server_info(self) -> dict:
        """What the server says it is running. An unreachable server is recorded, not fatal:
        the first request waits out the outage."""
        info: dict = {}
        try:
            info["models"] = [m.model_dump() for m in self.chat.models.list().data
                              if self.backend == "rocco" or m.id == self.model]
        except Exception as exc:  # noqa: BLE001 — record whatever went wrong
            info["models_error"] = repr(exc)
        if self.backend == "rocco":
            try:
                props = self.fetch_props()
                info["raw_props"] = props
                info["props"] = {k: props.get(k) for k in PROPS_RECORDED} | {
                    "chat_template_sha256":
                        hashlib.sha256(str(props.get("chat_template")).encode()).hexdigest()}
            except Exception as exc:  # noqa: BLE001
                info["props_error"] = repr(exc)
        return info

    def fetch_props(self) -> dict:
        reply = requests.get(self.base_url.removesuffix("/v1") + "/props", timeout=10)
        reply.raise_for_status()
        return reply.json()

    def verify_served(self, props: dict) -> None:
        """Stop unless the server is running the expected file, with vision if it is needed."""
        path = str(props.get("model_path", ""))
        if self.served_file and Path(path).name != self.served_file:
            raise ValueError(f"The server is running {path!r}, not {self.served_file!r}. Results "
                             "from different weights must not be pooled; if the change is "
                             "intended, set served_file in the config and use a new --workdir.")
        if self.require_vision and not (props.get("modalities") or {}).get("vision"):
            raise ValueError("The server has no vision file loaded (/props modalities.vision is "
                             "false), and both reflection stages send chart images.")

    def log(self, record: dict) -> None:
        if self.receipt_path is None:
            return
        record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
        with open(self.receipt_path, "a") as out:
            out.write(json.dumps(record, default=str) + "\n")

    # ---- chat ---------------------------------------------------------------

    def create_completion(self, messages, model=None, temperature=None, seed=None, max_tokens=4096):
        # FinAgent passes only messages and the stage's model; sampling is the config's.
        if model is not None and model != self.model:
            raise ValueError(f"A stage asked for model {model!r}; this provider serves "
                             f"{self.model!r}. Set every stage's model to {self.model!r}.")
        digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
        stage = calling_stage()
        problems = []
        for _ in range(self.incomplete_tries):
            asked = self.asked.get(digest, 0)
            self.asked[digest] = asked + 1
            call_seed = request_seed(self.seed, digest, asked)
            started = time.monotonic()
            response = self.send(messages, call_seed, stage)
            elapsed = round(time.monotonic() - started, 3)

            choice = response.choices[0]
            message = choice.message.model_dump()
            answer, thinking = split_thinking(message)
            usage = response.usage.model_dump() if response.usage else {}
            details = message.get("reasoning_details") or []
            thinking_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            thought = bool(thinking) or (self.backend == "openrouter" and bool(details or thinking_tokens))
            problem = None
            if choice.finish_reason != "stop":
                problem = f"finish_reason={choice.finish_reason!r} (max_tokens={self.max_tokens})"
            elif not answer:
                problem = "empty answer"
            elif not thought:
                problem = "no thinking returned; check the server's reasoning parser"
            self.log({"event": "call", "stage": stage, "attempt": asked, "seed": call_seed,
                      "messages_sha256": digest, "images": count_images(messages),
                      "response_id": response.id, "served_model": response.model,
                      "finish_reason": choice.finish_reason, "usage": usage,
                      "elapsed_s": elapsed, "problem": problem,
                      "answer": answer, "thinking": thinking, "reasoning_details": details})
            if problem is None:
                info = {k: usage.get(k, 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
                return answer, info
            problems.append(problem)
        raise IncompleteResponse(f"{stage}: {self.incomplete_tries} incomplete responses: {problems}")

    def request_body(self, messages, seed: int | None) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                "temperature": self.temperature, "top_p": self.top_p, "seed": seed}
        extra = {"top_k": self.top_k, "min_p": self.min_p}
        if self.backend == "rocco":
            extra["chat_template_kwargs"] = {"enable_thinking": True,
                                             "reasoning_effort": self.reasoning_effort}
        else:
            extra["reasoning"] = {"enabled": True, "exclude": False, "effort": self.reasoning_effort}
            # Fail rather than be routed to a provider that ignores a parameter.
            extra["provider"] = {"require_parameters": True, "allow_fallbacks": False}
        body = {k: v for k, v in body.items() if v is not None}
        body["extra_body"] = {k: v for k, v in extra.items() if v is not None}
        return body

    def send(self, messages, seed: int | None, stage: str):
        """One request, retried through an outage of up to outage_seconds."""
        body = self.request_body(messages, seed)
        deadline = time.monotonic() + self.outage_seconds
        while True:
            try:
                if self.backend == "rocco":
                    self.verify_served(self.fetch_props())
                return self.chat.chat.completions.create(**body)
            except RETRYABLE as exc:
                if "image input is not supported" in str(exc):
                    raise  # llama.cpp's 500 for this; waiting will not change the answer
                if time.monotonic() + self.retry_interval > deadline:
                    self.log({"event": "gave_up", "stage": stage, "error": repr(exc)})
                    raise
                self.log({"event": "retry", "stage": stage, "error": repr(exc)})
                print(f"RoccoProvider: {exc!r}; retrying in {self.retry_interval:g} s",
                      file=sys.stderr, flush=True)
                time.sleep(self.retry_interval)


def check_card(card: dict, body: dict, effort: str, max_tokens: int) -> None:
    """Refuse an OpenRouter model whose catalog entry cannot honour the request."""
    sent = {k for k in body if k not in ("model", "messages", "extra_body")}
    sent |= {k for k in body["extra_body"] if k != "provider"}
    supported = set(card.get("supported_parameters") or [])
    problems = [f"does not take {k}" for k in sorted(sent - supported)]
    efforts = (card.get("reasoning") or {}).get("supported_efforts") or []
    if effort not in efforts:
        problems.append(f"has no reasoning effort {effort!r} (it lists {efforts})")
    if "image" not in (card.get("architecture") or {}).get("input_modalities", []):
        problems.append("does not take image input, which both reflection stages send")
    limit = (card.get("top_provider") or {}).get("max_completion_tokens")
    if limit and max_tokens > limit:
        problems.append(f"allows {limit} completion tokens, not max_tokens={max_tokens}")
    if problems:
        raise ValueError(f"OpenRouter model {card.get('id')!r} " + "; ".join(problems))


def request_seed(seed: int | None, digest: str, asked: int) -> int | None:
    """A seed for the asked-th request of these messages in a run seeded `seed`."""
    if seed is None:
        return None
    mixed = hashlib.sha256(f"{seed}:{digest}:{asked}".encode()).digest()
    return int.from_bytes(mixed[:4], "little") & 0x7FFFFFFF


def split_thinking(message: dict) -> tuple[str, str]:
    """(answer, thinking). A reasoning parser returns thinking as `reasoning` or
    `reasoning_content`; without one it arrives inline, ending in </think>."""
    answer = message.get("content") or ""
    thinking = message.get("reasoning") or message.get("reasoning_content") or ""
    if "</think>" in answer:
        inline, answer = answer.split("</think>", 1)
        thinking = thinking or inline.replace("<think>", "", 1)
    return answer.strip(), thinking.strip()


def count_images(messages) -> int:
    return sum(1 for m in messages if isinstance(m.get("content"), list)
               for part in m["content"] if part.get("type") == "image_url")


def calling_stage() -> str:
    """The FinAgent prompt class making this request, e.g. DecisionTrading (receipts only)."""
    frame = sys._getframe(1)
    while frame is not None:
        owner = frame.f_locals.get("self")
        if owner is not None and type(owner).__module__.startswith("finagent.prompt."):
            return type(owner).__name__
        frame = frame.f_back
    return "unknown"
