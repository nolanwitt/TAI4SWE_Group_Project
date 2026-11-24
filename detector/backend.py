"""llama.cpp `llama-server` client for the detector (OpenAI-compatible chat endpoint + /props, /tokenize).

Adapted from the SEAI shrinking-code harness (harness/backends.py): retry only what retrying can fix,
separate context overflow from other errors, check the server's context against what we expect, and
record model file / build / sampling settings with every result.
"""
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


class BackendError(Exception):
    """Not worth retrying (bad request, unexpected reply)."""


class RetryableError(BackendError):
    """Server down, restarting, overloaded: wait and try again."""


class ContextOverflow(BackendError):
    """The server rejected the prompt as too long for its context."""


@dataclass(frozen=True)
class Completion:
    text: str
    reasoning: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None  # "length" = cut off at max_tokens


def with_retries(fn, attempts=8, base_delay=5.0, max_delay=300.0, sleep=time.sleep, log=print):
    """Retry RetryableError with exponential backoff (~20 min total), e.g. through a server restart."""
    for k in range(attempts):
        try:
            return fn()
        except RetryableError as e:
            if k == attempts - 1:
                raise
            delay = min(base_delay * 2 ** k, max_delay)
            log(f"  retryable error ({e}); retry {k + 1}/{attempts - 1} in {delay:.0f}s")
            sleep(delay)


def _request(url, payload=None, timeout=900):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if payload is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        if e.code == 429 or e.code >= 500:
            raise RetryableError(f"HTTP {e.code}: {body[:300]}") from e
        if e.code == 400 and "context" in body.lower():
            raise ContextOverflow(f"HTTP 400: {body[:300]}") from e
        raise BackendError(f"HTTP {e.code}: {body[:300]}") from e
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        raise RetryableError(f"cannot reach {url}: {e}") from e
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise BackendError(f"non-JSON reply from {url}: {raw[:300]}") from e


class LlamaServer:
    def __init__(self, base_url="http://127.0.0.1:8080", timeout=900):
        self.base_url, self.timeout = base_url.rstrip("/"), timeout
        self._props = None

    def props(self):
        if self._props is None:
            self._props = with_retries(lambda: _request(f"{self.base_url}/props", timeout=30))
        return self._props

    @property
    def n_ctx(self):
        return self.props()["default_generation_settings"]["n_ctx"]

    def describe(self):
        """Model file, build and server sampling settings, recorded with every result row."""
        p = self.props()
        gen = p.get("default_generation_settings") or {}
        params = gen.get("params") or {}
        return {"model_file": Path((p.get("model_path") or "").replace("\\", "/")).name,
                "build": p.get("build_info"), "n_ctx": gen.get("n_ctx"),
                "server_temperature": params.get("temperature"), "server_top_p": params.get("top_p")}

    def tokenize(self, text):
        return len(with_retries(lambda: _request(f"{self.base_url}/tokenize", {"content": text}))["tokens"])

    def complete(self, system, user, *, schema, think, max_tokens, temperature=None, seed=None):
        payload = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"schema": schema}},
            "chat_template_kwargs": {"reasoning_effort": think},  # gpt-oss: low|medium|high
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if seed is not None:
            payload["seed"] = seed
        data = with_retries(lambda: _request(f"{self.base_url}/v1/chat/completions", payload, self.timeout))
        try:
            choice = data["choices"][0]
            msg = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise BackendError(f"unexpected reply: {str(data)[:300]}") from e
        usage = data.get("usage") or {}
        return Completion(msg.get("content") or "", msg.get("reasoning_content"),
                          usage.get("prompt_tokens"), usage.get("completion_tokens"),
                          choice.get("finish_reason"))
