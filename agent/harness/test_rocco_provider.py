"""
Tests for harness/rocco_provider.py. Run from agent/:  .venv/bin/python harness/test_rocco_provider.py
(pytest-compatible, but pytest is not required.)

No model is called. Each test starts a stub of the Rocco API on a free local
port (the server's /v1/chat/completions, /v1/models and /props) that answers from a
script and records every request body, so the tests check what would go on the
wire. Neither OpenAI nor OpenRouter is contacted: embeddings are not exercised
here (they are upstream's code), only where their client points, and the
Gemini route's requests are redirected to the stub after it is built. About 15 seconds, most of
it FinAgent's own 10-second wait before re-asking a malformed answer.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT))
os.chdir(AGENT)  # the embedding config path is relative to agent/
os.environ.setdefault("OPENAI_API_KEY", "unused-by-these-tests")

from mmengine.config import Config  # noqa: E402
from openai import BadRequestError, InternalServerError, OpenAI  # noqa: E402

from finagent.prompt.trading.decision import DecisionTrading  # noqa: E402
from harness.rocco_provider import IncompleteResponse, RoccoProvider, request_seed  # noqa: E402

DECISION = ('<output><string name="action">BUY</string>'
            '<string name="reasoning">Momentum.</string></output>')
MESSAGES = [{"role": "system", "content": "You are a trader."},
            {"role": "user", "content": [{"type": "text", "text": "Decide."},
                                         {"type": "image_url",
                                          "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]}]


GEMINI_ROUTE = dict(Config.fromfile("configs/exp/trading/SPY.py").routes["openrouter"])
# As OpenRouter's public catalog listed it on 2026-11-01 (trimmed).
GEMINI_CARD = {"id": "google/gemini-3.8-flash", "object": "model", "created": 0, "owned_by": "google",
               "architecture": {"input_modalities": ["text", "image", "video", "file", "audio"]},
               "supported_parameters": ["include_reasoning", "max_tokens", "reasoning",
                                        "reasoning_effort", "response_format", "seed", "stop",
                                        "structured_outputs", "temperature", "tool_choice", "tools",
                                        "top_p"],
               "reasoning": {"mandatory": True, "supported_efforts": ["high", "medium", "low"]},
               "top_provider": {"max_completion_tokens": 65536}}


def reply(content=DECISION, thinking="Let me think.", finish="stop", field="reasoning_content"):
    message = {"role": "assistant", "content": content}
    if thinking is not None:
        message[field] = thinking
    return 200, {"id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "rocco",
                 "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                 "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}}


def error(status):
    return status, {"error": {"message": f"stub {status}", "type": "stub", "code": status}}


class Stub:
    """A scripted Rocco: each chat request takes the next scripted reply."""

    def __init__(self, *script, models=None):
        self.script, self.bodies = list(script), []
        self.props_status = 200
        self.props = {"model_path": "/models/Qwen3.8-27B-UD-Q4_K_M.gguf", "chat_template": "t",
                      "build_info": "stub", "modalities": {"vision": True}}
        self.models = models or [{"id": "rocco", "object": "model", "created": 0,
                                  "owned_by": "vllm", "max_model_len": 32768}]
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/v1/models":
                    self.send(200, {"object": "list", "data": stub.models})
                elif self.path == "/props":
                    self.send(stub.props_status, stub.props)
                else:
                    self.send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.bodies.append(body)
                self.send(*stub.script.pop(0))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def provider(self, **settings) -> RoccoProvider:
        settings = {"retry_interval": 0.01, **settings}
        return RoccoProvider("configs/openai_config.json", base_url=self.url, **settings)

    def openrouter(self, **settings) -> RoccoProvider:
        """The Gemini route as configured, with its requests sent to this stub instead."""
        saved = os.environ.get("OPENROUTER_API_KEY")
        os.environ["OPENROUTER_API_KEY"] = "test-key"
        try:
            provider = RoccoProvider("configs/openai_config.json", **{**GEMINI_ROUTE, **settings},
                                     retry_interval=0.01)
        finally:
            if saved is None:
                os.environ.pop("OPENROUTER_API_KEY")
            else:
                os.environ["OPENROUTER_API_KEY"] = saved
        assert str(provider.chat.base_url).startswith("https://openrouter.ai/api/v1")
        provider.chat = OpenAI(api_key="test-key", base_url=self.url, max_retries=0)
        return provider

    def close(self):
        self.server.shutdown()


def receipts(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_request_matches_the_rocco_contract_and_returns_only_the_answer():
    stub = Stub(reply())
    try:
        with tempfile.TemporaryDirectory() as run:
            provider = stub.provider(seed=3)
            provider.start_receipts(run)
            answer, info = provider.create_completion(MESSAGES, model="rocco")
            assert answer == DECISION
            assert info == {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}

            body = stub.bodies[0]
            expected = {"model": "rocco", "messages": MESSAGES, "max_tokens": 16384,
                        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                        "chat_template_kwargs": {"enable_thinking": True,
                                                 "reasoning_effort": "xhigh"}}
            assert {k: body.get(k) for k in expected} == expected, body
            assert isinstance(body["seed"], int)

            start, call = receipts(Path(run) / "calls.jsonl")
            assert start["event"] == "start" and start["settings"]["seed"] == 3
            assert start["server"]["models"][0]["max_model_len"] == 32768
            props = start["server"]["props"]
            assert props["model_path"].endswith("UD-Q4_K_M.gguf") and props["build_info"] == "stub"
            assert "chat_template" not in props and len(props["chat_template_sha256"]) == 64
            assert call["thinking"] == "Let me think." and call["answer"] == DECISION
            assert call["seed"] == body["seed"] and call["images"] == 1 and call["problem"] is None
    finally:
        stub.close()


def test_thinking_is_kept_out_of_the_answer_in_every_server_format():
    stub = Stub(reply(field="reasoning"), reply(content=f"<think>Inline.</think>\n{DECISION}",
                                                thinking=None))
    try:
        provider = stub.provider()
        assert provider.create_completion(MESSAGES)[0] == DECISION
        assert provider.create_completion(MESSAGES)[0] == DECISION
    finally:
        stub.close()


def test_an_incomplete_answer_is_asked_again_with_a_new_seed():
    stub = Stub(reply(finish="length"), reply(thinking=""), reply())
    try:
        with tempfile.TemporaryDirectory() as run:
            provider = stub.provider()
            provider.start_receipts(run)
            assert provider.create_completion(MESSAGES)[0] == DECISION
            seeds = [b["seed"] for b in stub.bodies]
            assert len(set(seeds)) == 3, seeds
            problems = [r["problem"] for r in receipts(Path(run) / "calls.jsonl")[1:]]
            assert problems[0].startswith("finish_reason='length'") and "no thinking" in problems[1]
            assert problems[2] is None
    finally:
        stub.close()


def test_the_run_stops_after_incomplete_tries():
    stub = Stub(reply(finish="length"), reply(finish="length"), reply(finish="length"))
    try:
        try:
            stub.provider().create_completion(MESSAGES)
        except IncompleteResponse as exc:
            assert "3 incomplete responses" in str(exc)
        else:
            raise AssertionError("three truncated answers were accepted")
    finally:
        stub.close()


def test_seeds_follow_the_run_seed_and_are_reproducible():
    first = request_seed(1, "abc", 0)
    assert first == request_seed(1, "abc", 0)              # the same run asks the same way
    assert first != request_seed(2, "abc", 0)              # another repeat samples differently
    assert first != request_seed(1, "abc", 1)              # a re-ask samples differently
    assert first != request_seed(1, "abd", 0)              # other messages, other seed
    assert request_seed(None, "abc", 0) is None


def test_an_outage_is_waited_out_then_given_up_on():
    stub = Stub(error(503), error(503), reply())
    try:
        with tempfile.TemporaryDirectory() as run:
            provider = stub.provider()
            provider.start_receipts(run)
            assert provider.create_completion(MESSAGES)[0] == DECISION
            events = [r["event"] for r in receipts(Path(run) / "calls.jsonl")]
            assert events == ["start", "retry", "retry", "call"], events
    finally:
        stub.close()

    stub = Stub(*[error(503)] * 50)
    try:
        try:
            stub.provider(outage_seconds=0.05).create_completion(MESSAGES)
        except InternalServerError:
            pass
        else:
            raise AssertionError("an outage longer than outage_seconds did not stop the run")
    finally:
        stub.close()


def test_a_rejected_request_stops_at_once():
    stub = Stub(error(400), reply())
    try:
        try:
            stub.provider().create_completion(MESSAGES)
        except BadRequestError:
            assert len(stub.bodies) == 1
        else:
            raise AssertionError("a 400 was not raised")
    finally:
        stub.close()


def test_the_wrong_model_file_stops_the_run_at_start_and_mid_run():
    stub = Stub(reply())
    try:
        with tempfile.TemporaryDirectory() as run:
            provider = stub.provider(served_file="Qwen3.8-27B-UD-Q4_K_M.gguf")
            provider.start_receipts(run)
            assert provider.create_completion(MESSAGES)[0] == DECISION
            stub.props = {**stub.props, "model_path": "/models/Qwen3.8-27B-Uncensored.gguf"}
            for action in (lambda: provider.create_completion(MESSAGES),
                           lambda: stub.provider(served_file="Qwen3.8-27B-UD-Q4_K_M.gguf").start_receipts(run)):
                try:
                    action()
                except ValueError as exc:
                    assert "Uncensored" in str(exc)
                else:
                    raise AssertionError("other weights were accepted")
            assert len(stub.bodies) == 1  # no request reached the other model
    finally:
        stub.close()


def test_missing_vision_stops_finagent_but_not_a_text_only_caller():
    stub = Stub(reply())
    stub.props = {**stub.props, "modalities": {"vision": False}}
    try:
        with tempfile.TemporaryDirectory() as run:
            try:
                stub.provider().start_receipts(run)
            except ValueError as exc:
                assert "vision" in str(exc)
            else:
                raise AssertionError("FinAgent would have started with no way to read charts")
            provider = stub.provider()
            provider.require_vision = False
            provider.start_receipts(run)
            assert provider.create_completion(MESSAGES)[0] == DECISION
    finally:
        stub.close()


def test_an_unsupported_image_is_not_retried():
    stub = Stub((500, {"error": {"code": 500, "type": "server_error", "message":
                                 "image input is not supported - hint: provide the mmproj"}}))
    try:
        started = time.monotonic()
        try:
            stub.provider(retry_interval=30).create_completion(MESSAGES)
        except InternalServerError:
            assert len(stub.bodies) == 1 and time.monotonic() - started < 10
        else:
            raise AssertionError("the rejection was not raised")
    finally:
        stub.close()


def test_an_unreachable_props_is_waited_out_like_any_outage():
    stub = Stub(reply())
    stub.props_status = 503
    try:
        with tempfile.TemporaryDirectory() as run:
            provider = stub.provider(served_file="Qwen3.8-27B-UD-Q4_K_M.gguf", retry_interval=0.2)
            provider.start_receipts(run)  # recorded, not fatal
            threading.Timer(0.5, lambda: setattr(stub, "props_status", 200)).start()
            assert provider.create_completion(MESSAGES)[0] == DECISION
            records = receipts(Path(run) / "calls.jsonl")
            assert "props_error" in records[0]["server"] and "retry" in [r["event"] for r in records]
    finally:
        stub.close()


def test_the_speed_test_sends_requests_together_and_adds_up_their_tokens():
    sys.path.insert(0, str(AGENT / "harness"))
    from pilot_rocco import speed_test
    stub = Stub(reply(), reply(), reply(finish="length"))
    try:
        with tempfile.TemporaryDirectory() as run:
            provider = stub.provider(reasoning_effort="medium")
            provider.start_receipts(run)
            rows = speed_test(provider, [1, 2])
            assert [r["at_once"] for r in rows] == [1, 2] and rows[1]["tokens"] == 100
            assert sum(r["cut_off"] for r in rows) == 1
            assert len({b["seed"] for b in stub.bodies}) == 3  # each task its own seed
            assert stub.bodies[0]["chat_template_kwargs"]["reasoning_effort"] == "medium"
            logged = [r for r in receipts(Path(run) / "calls.jsonl") if r["event"] == "speed"]
            assert len(logged) == 2
    finally:
        stub.close()


def test_a_stage_pinned_to_another_model_is_refused():
    stub = Stub()
    try:
        try:
            stub.provider().create_completion(MESSAGES, model="gpt-4o-2024-08-06")
        except ValueError as exc:
            assert "gpt-4o-2024-08-06" in str(exc) and not stub.bodies
        else:
            raise AssertionError("a GPT-pinned stage was sent to Rocco")
    finally:
        stub.close()


def test_receipts_refuse_a_model_rocco_does_not_serve():
    stub = Stub()
    try:
        with tempfile.TemporaryDirectory() as run:
            try:
                stub.provider(model="qwen-other").start_receipts(run)
            except ValueError as exc:
                assert "serves ['rocco']" in str(exc)
            else:
                raise AssertionError("an unserved model name was accepted")
    finally:
        stub.close()


def test_embeddings_stay_on_openai_whatever_OPENAI_BASE_URL_says():
    stub = Stub()
    saved = os.environ.get("OPENAI_BASE_URL")
    os.environ["OPENAI_BASE_URL"] = stub.url
    try:
        provider = stub.provider()
        assert str(provider.client.base_url).startswith("https://api.openai.com/v1")
        assert str(provider.chat.base_url).startswith(stub.url)
    finally:
        if saved is None:
            os.environ.pop("OPENAI_BASE_URL")
        else:
            os.environ["OPENAI_BASE_URL"] = saved
        stub.close()


def test_a_real_finagent_stage_parses_the_answer_and_its_re_ask_gets_a_new_seed():
    stub = Stub(reply(content="<output>no action here</output>"), reply())
    try:
        with tempfile.TemporaryDirectory() as run:
            provider = stub.provider()
            provider.start_receipts(run)
            stage = DecisionTrading(model="rocco")
            response, _ = stage.get_response_dict(provider=provider, model=stage.model,
                                                  messages=MESSAGES)
            assert response["action"] == "BUY"
            assert stub.bodies[0]["seed"] != stub.bodies[1]["seed"]
            calls = [r for r in receipts(Path(run) / "calls.jsonl") if r["event"] == "call"]
            assert [c["stage"] for c in calls] == ["DecisionTrading"] * 2
    finally:
        stub.close()


def test_the_gemini_route_sends_only_what_its_catalog_entry_takes():
    stub = Stub(reply(field="reasoning"), models=[GEMINI_CARD])
    try:
        with tempfile.TemporaryDirectory() as run:
            provider = stub.openrouter(seed=2)
            provider.start_receipts(run)
            assert provider.create_completion(MESSAGES, model="google/gemini-3.8-flash")[0] == DECISION
            body = stub.bodies[0]
            assert body["model"] == "google/gemini-3.8-flash" and isinstance(body["seed"], int)
            assert body["temperature"] == 1.0 and body["top_p"] == 0.95
            assert "top_k" not in body and "min_p" not in body and "chat_template_kwargs" not in body
            assert body["reasoning"] == {"enabled": True, "exclude": False, "effort": "high"}
            assert body["provider"] == {"require_parameters": True, "allow_fallbacks": False}
    finally:
        stub.close()


def test_the_gemini_route_refuses_a_catalog_entry_that_cannot_honour_it():
    cases = [({"supported_parameters": ["max_tokens", "reasoning", "temperature", "top_p"]},
              "does not take seed"),
             ({"reasoning": {"supported_efforts": ["low", "medium"]}}, "no reasoning effort 'high'"),
             ({"architecture": {"input_modalities": ["text"]}}, "does not take image input")]
    for change, expected in cases:
        stub = Stub(models=[{**GEMINI_CARD, **change}])
        try:
            with tempfile.TemporaryDirectory() as run:
                try:
                    stub.openrouter().start_receipts(run)
                except ValueError as exc:
                    assert expected in str(exc), str(exc)
                else:
                    raise AssertionError(f"accepted a model that {expected}")
        finally:
            stub.close()
    stub = Stub(models=[GEMINI_CARD])
    try:
        with tempfile.TemporaryDirectory() as run:
            try:
                stub.openrouter(top_k=20).start_receipts(run)
            except ValueError as exc:
                assert "does not take top_k" in str(exc)
            else:
                raise AssertionError("top_k was accepted for a model that does not take it")
    finally:
        stub.close()


def test_openrouter_thinking_may_show_only_as_reasoning_tokens():
    tokens_only = reply(thinking=None)
    tokens_only[1]["usage"]["completion_tokens_details"] = {"reasoning_tokens": 40}
    stub = Stub(tokens_only, models=[GEMINI_CARD])
    try:
        assert stub.openrouter().create_completion(MESSAGES)[0] == DECISION
    finally:
        stub.close()
    stub = Stub(reply(thinking=None), reply(thinking=None), reply(thinking=None), models=[GEMINI_CARD])
    try:
        try:
            stub.openrouter().create_completion(MESSAGES)
        except IncompleteResponse:
            pass
        else:
            raise AssertionError("an answer with no sign of thinking was accepted")
    finally:
        stub.close()


def test_run_arm_will_not_continue_a_folder_made_on_another_route():
    sys.path.insert(0, str(AGENT / "harness"))
    from run_arm import check_same_route
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        check_same_route(run, GEMINI_ROUTE)  # a new folder is fine
        (run / "config.py").write_text('provider = dict(backend="rocco", model="rocco", '
                                       'reasoning_effort="xhigh")\n')
        try:
            check_same_route(run, GEMINI_ROUTE)
        except SystemExit as exc:
            assert "backend='rocco'" in str(exc)
        else:
            raise AssertionError("a Rocco folder would have been continued on Gemini")
        (run / "config.py").write_text(f"provider = dict({', '.join(f'{k}={v!r}' for k, v in GEMINI_ROUTE.items())})\n")
        check_same_route(run, GEMINI_ROUTE)
        rocco = {"backend": "rocco", "model": "rocco", "reasoning_effort": "xhigh"}
        (run / "config.py").write_text('provider = dict(backend="rocco", model="rocco", '
                                       'reasoning_effort="xhigh", served_file="old.gguf")\n')
        try:
            check_same_route(run, {**rocco, "served_file": "new.gguf"})
        except SystemExit as exc:
            assert "served_file" in str(exc)
        else:
            raise AssertionError("a run on other weights would have been continued")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}", flush=True)
        except Exception as exc:  # noqa: BLE001 — report every failure, then exit non-zero
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
