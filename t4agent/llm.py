"""House-route chat client (stdlib only) with a hard per-unit request budget.

Production contract (docs/HOUSE-MODEL.md): POST ``$MODEL_ENDPOINT/v1/chat/completions`` with
``Authorization: Bearer $MODEL_TOKEN`` and ``model = $MODEL_NAME``, through the injected proxy
variables (urllib reads them from the environment). The route admits 25 requests per unit and at
most 4,000 output tokens per request; every admitted request counts, retries included, so this
client never retries on its own and refuses to send once its budget is spent.

Thinking is on by default on the House model; ``thinking=False`` sends
``chat_template_kwargs.enable_thinking = false``. ``T4_DEV_OPENROUTER=1`` (local development
only, never set in the image) translates that switch to OpenRouter's ``reasoning`` parameter
and pins the DekaLLM fp8 endpoint so local runs match the House snapshot.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

from .unit import log

MAX_OUTPUT_TOKENS = 4000


class BudgetExhausted(RuntimeError):
    pass


class ModelError(RuntimeError):
    pass


class HouseClient:
    def __init__(self, max_requests: int, deadline: float):
        self.endpoint = os.environ.get("MODEL_ENDPOINT", "").strip().rstrip("/")
        self.token = os.environ.get("MODEL_TOKEN", "").strip()
        self.model = os.environ.get("MODEL_NAME", "").strip()
        self.dev_openrouter = os.environ.get("T4_DEV_OPENROUTER") == "1"
        try:
            self.seed = int(os.environ.get("QFBENCH_SEED", "20261025"))
        except ValueError:
            self.seed = 20261025
        self.max_requests = max_requests
        self.deadline = deadline
        self.sent = 0
        self.dead = False  # set on a config error or a budget refusal: send nothing more
        self.lock = threading.Lock()
        self.usage: list[dict] = []
        self.last_status: int | None = None

    @property
    def available(self) -> bool:
        return bool(self.endpoint and self.model) and not self.dead

    def remaining(self) -> int:
        with self.lock:
            return max(0, self.max_requests - self.sent)

    def _url(self) -> str:
        base = self.endpoint
        if not base.endswith("/v1"):
            base += "/v1"
        return base + "/chat/completions"

    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 3000,
        thinking: bool = False,
        temperature: float = 0.0,
        seed_offset: int = 0,
        timeout: float = 170.0,
    ) -> str:
        if not self.available:
            raise ModelError("model endpoint unavailable")
        left = self.deadline - time.monotonic()
        if left < 25:
            raise ModelError("no time left for a model call")
        timeout = max(15.0, min(timeout, left - 5))
        with self.lock:
            if self.sent >= self.max_requests:
                raise BudgetExhausted("request budget spent")
            self.sent += 1
            n = self.sent
        body: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(min(max_tokens, MAX_OUTPUT_TOKENS)),
            "temperature": temperature,
            "seed": self.seed + seed_offset,
        }
        if self.dev_openrouter:
            body["reasoning"] = {"enabled": bool(thinking)}
            body["provider"] = {"order": ["DekaLLM"], "allow_fallbacks": False}
        elif not thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            self._url(), data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        t0 = time.monotonic()
        try:
            payload = _post_with_wall_clock(req, timeout)
        except urllib.error.HTTPError as exc:
            text = ""
            try:
                text = exc.read().decode("utf-8", "replace")[:300]
            except Exception:  # noqa: BLE001
                pass
            if exc.code in (401, 404) or (exc.code == 403 and "grant_denied" in text):
                self.dead = True
            self.last_status = exc.code
            if exc.code in (400, 401, 403):
                with self.lock:  # refused before admission: the House does not count it
                    self.sent -= 1
            log(f"request {n} HTTP {exc.code}: {text[:160]}")
            raise ModelError(f"HTTP {exc.code}") from exc
        except Exception as exc:  # noqa: BLE001 - timeouts, resets, bad JSON
            log(f"request {n} failed after {time.monotonic() - t0:.0f}s: {type(exc).__name__}")
            raise ModelError(type(exc).__name__) from exc
        try:
            choice = payload["choices"][0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            if isinstance(content, list):  # content parts
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            if not isinstance(content, str):
                content = str(content)
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ModelError("bad envelope") from exc
        usage = payload.get("usage") or {}
        self.usage.append(
            {
                "n": n,
                "secs": round(time.monotonic() - t0, 1),
                "prompt": usage.get("prompt_tokens"),
                "completion": usage.get("completion_tokens"),
                "finish": choice.get("finish_reason"),
            }
        )
        log(f"request {n} ok {self.usage[-1]}")
        return strip_thinking(content)


def _post_with_wall_clock(req: urllib.request.Request, timeout: float) -> dict:
    """urlopen in a daemon thread, abandoned (not joined) once ``timeout`` wall seconds pass."""
    box: dict = {}

    def work() -> None:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                box["payload"] = json.loads(resp.read().decode("utf-8"))
        except BaseException as exc:  # noqa: BLE001 - handed to the caller
            box["error"] = exc

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        raise TimeoutError(f"no complete reply within {timeout:.0f}s")
    if "error" in box:
        raise box["error"]
    return box["payload"]


def strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in text:  # unterminated thinking: nothing usable after it
        text = text.split("<think>", 1)[0]
    return text.strip()


def _loads(blob: str):
    """json.loads, then a lenient retry: raw control characters, trailing commas, smart quotes."""
    try:
        return json.loads(blob)
    except ValueError:
        pass
    fixed = re.sub(r",\s*([}\]])", r"\1", blob)
    try:
        return json.loads(fixed, strict=False)
    except ValueError:
        pass
    fixed = fixed.replace("“", '"').replace("”", '"')
    return json.loads(fixed, strict=False)


def extract_json(text: str):
    """The largest parseable JSON object in a reply (fenced or bare)."""
    best = None
    for c in re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S):
        try:
            obj = _loads(c)
            if best is None or len(c) > best[0]:
                best = (len(c), obj)
        except ValueError:
            pass
    if best is not None:
        return best[1]
    return _scan(text)


def _scan(text: str):
    # scan for balanced top-level objects, outermost first
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for s in starts:
        depth = 0
        in_str = False
        esc = False
        for j in range(s, len(text)):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return _loads(text[s : j + 1])
                    except ValueError:
                        break
        # try the next start
    raise ValueError("no JSON object in reply")
