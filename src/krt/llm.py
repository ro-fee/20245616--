"""Kimi K3 through the OpenAI-compatible endpoint, with retry and usage accounting.

Usage is accumulated per session; `cached_tokens` (prefix cache hits, billed at a
lower input price) is read when the provider reports it.
"""
import os
import random
import time


class Usage:
    def __init__(self):
        self.prompt = self.completion = self.cached = self.calls = 0

    def add(self, usage):
        if usage is None:
            return
        self.calls += 1
        self.prompt += getattr(usage, "prompt_tokens", 0) or 0
        self.completion += getattr(usage, "completion_tokens", 0) or 0
        cached = getattr(usage, "cached_tokens", None)
        details = getattr(usage, "prompt_tokens_details", None)
        if cached is None and details is not None:
            cached = getattr(details, "cached_tokens", 0)
        self.cached += cached or 0

    def cost(self, price_in, price_cached, price_out):
        """Prices per million tokens."""
        fresh = max(0, self.prompt - self.cached)
        return (fresh * price_in + self.cached * price_cached + self.completion * price_out) / 1e6

    def as_dict(self):
        return {"calls": self.calls, "prompt_tokens": self.prompt,
                "cached_tokens": self.cached, "completion_tokens": self.completion}


class ChatModel:
    def __init__(self, model=None, base_url=None, api_key=None, temperature=0.0,
                 max_tokens=1024, retries=5, timeout=180):
        from openai import OpenAI
        key = api_key or os.environ.get("KIMI_API_KEY")
        if not key:
            raise SystemExit("KIMI_API_KEY is not set")
        self.client = OpenAI(api_key=key, timeout=timeout,
                             base_url=base_url or os.environ.get("KIMI_BASE_URL", "https://api.moonshot.cn/v1"))
        self.model = model or os.environ.get("KIMI_MODEL", "kimi-k3")
        self.temperature, self.max_tokens, self.retries = temperature, max_tokens, retries
        self.usage = Usage()

    def complete(self, messages, tools):
        """Return the assistant message as a plain dict {role, content, tool_calls}."""
        for attempt in range(1, self.retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, tools=tools, tool_choice="auto",
                    temperature=self.temperature, max_tokens=self.max_tokens)
                break
            except Exception:                                   # noqa: BLE001
                if attempt == self.retries:
                    raise
                time.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))
        self.usage.add(resp.usage)
        msg = resp.choices[0].message
        calls = [{"id": c.id, "type": "function",
                  "function": {"name": c.function.name, "arguments": c.function.arguments}}
                 for c in (msg.tool_calls or [])]
        out = {"role": "assistant", "content": msg.content or ""}
        if calls:
            out["tool_calls"] = calls
        return out
