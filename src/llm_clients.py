"""Unified API clients for OpenAI, Gemini, and DeepSeek with strict JSON parsing,
exact token/cost accounting, retries, and hard budget caps.
Never logs or prints API keys.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Official standard pricing (USD per 1M tokens) as of Dec 2026
PRICING_PER_M = {
    "gpt-6.2-sol": {"in": 2.00, "cached_in": 0.10, "out": 10.00},
    "gpt-5.4": {"in": 2.50, "cached_in": 0.25, "out": 15.00},
    "gpt-5-mini": {"in": 0.25, "cached_in": 0.025, "out": 2.00},
    "gemini-4-neon": {"in": 3.00, "cached_in": 0.15, "out": 15.00},
    "gemini-4-carbon": {"in": 1.25, "cached_in": 0.125, "out": 10.00},
    "gemini-3.8-flash": {"in": 0.30, "cached_in": 0.03, "out": 2.50},
    "deepseek-flash": {"in": 0.00, "cached_in": 0.00, "out": 0.00},  # User unlimited tier
    "deepseek-v4-pro": {"in": 0.00, "cached_in": 0.00, "out": 0.00},
}


def load_env(env_path: pathlib.Path | None = None) -> dict[str, str]:
    p = env_path or (ROOT / ".env")
    cfg = dict(os.environ)
    if p.exists():
        for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if v:
                cfg[k] = v
    return cfg


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> float:
    p = PRICING_PER_M.get(model)
    if not p:
        for k, v in PRICING_PER_M.items():
            if model.startswith(k):
                p = v
                break
    if not p:
        return 0.0
    uncached = max(0, prompt_tokens - cached_tokens)
    return (uncached * p["in"] + cached_tokens * p["cached_in"] + completion_tokens * p["out"]) / 1_000_000.0


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from model text, tolerating code fences and raw newlines."""
    s = (text or "").strip()
    if not s:
        raise ValueError("Empty response text")
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.DOTALL)
    if fence:
        s = fence.group(1).strip()
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            s = s[start : end + 1]
    try:
        obj = json.loads(s, strict=False)
    except json.JSONDecodeError:
        # Repair unescaped backslashes from LaTeX inside JSON strings (e.g. \alpha -> \\alpha)
        s_fixed = re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r"\\\\", s)
        obj = json.loads(s_fixed, strict=False)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    return obj


@dataclass
class BudgetTracker:
    cap_usd: float = 100.0
    spent_usd: float = 0.0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def check_or_raise(self):
        with self._lock:
            if self.spent_usd >= self.cap_usd:
                raise RuntimeError(f"Budget cap reached: ${self.spent_usd:.3f} >= ${self.cap_usd:.2f}")

    def record(self, model: str, pt: int, ct: int, cached: int = 0, rt: int = 0) -> float:
        c = estimate_cost_usd(model, pt, ct, cached)
        with self._lock:
            self.calls += 1
            self.prompt_tokens += pt
            self.completion_tokens += ct
            self.cached_tokens += cached
            self.reasoning_tokens += rt
            self.spent_usd += c
        return c

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "spent_usd": round(self.spent_usd, 4),
                "cap_usd": self.cap_usd,
            }


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def call_llm(
    provider: str,
    model: str,
    prompt: str,
    *,
    system: str = "",
    cfg: dict[str, str] | None = None,
    budget: BudgetTracker | None = None,
    temperature: float | None = None,
    max_tokens: int = 4096,
    reasoning_effort: str | None = None,
    reasoning_budget_tokens: int | None = None,
    top_p: float | None = None,
    thinking_level: str | None = None,
    expect_json: bool = False,
    seed: int | None = None,
    timeout: int = 240,
    max_retries: int = 4,
    strict_max_tokens: bool = False,
    gemini_use_relay: bool = False,
) -> dict[str, Any]:
    """Call OpenAI / Gemini / DeepSeek with unified return schema."""
    cfg = cfg or load_env()
    if budget is not None:
        budget.check_or_raise()

    last_err: Exception | None = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            if provider == "openai":
                key = cfg["OPENAI_API_KEY"]
                base = (cfg.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
                headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
                msgs = []
                if system:
                    msgs.append({"role": "system", "content": system})
                msgs.append({"role": "user", "content": prompt})
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": msgs,
                    "max_completion_tokens": max_tokens,
                }
                if reasoning_effort:
                    payload["reasoning_effort"] = reasoning_effort
                if expect_json:
                    payload["response_format"] = {"type": "json_object"}
                if seed is not None:
                    payload["seed"] = seed
                if temperature is not None and not reasoning_effort:
                    payload["temperature"] = temperature

                body = _post_json(f"{base}/chat/completions", headers, payload, timeout=timeout)
                dt = time.perf_counter() - t0
                msg = body["choices"][0]["message"]
                text = (msg.get("content") or "").strip()
                obs_model = body.get("model", model)
                u = body.get("usage", {})
                pt = int(u.get("prompt_tokens", 0))
                ct = int(u.get("completion_tokens", 0))
                cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
                finish = body["choices"][0].get("finish_reason", "")

            elif provider == "gemini":
                if gemini_use_relay:
                    key = cfg["GEMINI_RELAY_API_KEY"].strip()
                    base = (cfg.get("GEMINI_RELAY_BASE_URL") or "https://kedaya.ai/v1").strip().rstrip("/")
                    root_base = base[:-3] if base.endswith("/v1") else base
                    url = f"{root_base}/v1beta/models/{model}:generateContent"
                else:
                    key = cfg.get("GEMINI_API_KEY") or cfg["GOOGLE_API_KEY"]
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                headers = {"Content-Type": "application/json", "x-goog-api-key": key}
                if strict_max_tokens:
                    eff_max = max_tokens
                else:
                    eff_max = max(max_tokens, 16384 if thinking_level else max_tokens)
                    if attempt > 0:
                        eff_max = min(32768, eff_max * (2 ** attempt))
                gcfg: dict[str, Any] = {"maxOutputTokens": eff_max}
                if temperature is not None:
                    eff_temp = temperature if attempt == 0 else max(temperature, min(0.4, 0.15 * attempt))
                    gcfg["temperature"] = eff_temp
                if expect_json:
                    gcfg["responseMimeType"] = "application/json"
                if thinking_level:
                    gcfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
                if seed is not None:
                    gcfg["seed"] = seed
                payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gcfg}
                if system:
                    payload["systemInstruction"] = {"parts": [{"text": system}]}

                body = _post_json(url, headers, payload, timeout=timeout)
                dt = time.perf_counter() - t0
                cands = body.get("candidates", [])
                if not cands:
                    raise ValueError(f"No Gemini candidates: {str(body)[:240]}")
                parts = cands[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                obs_model = body.get("modelVersion", model)
                u = body.get("usageMetadata", {})
                pt = int(u.get("promptTokenCount", 0))
                cand_t = int(u.get("candidatesTokenCount", 0))
                rt = int(u.get("thoughtsTokenCount", 0))
                ct = cand_t + rt  # Gemini bills thinking tokens as output tokens
                cached = int(u.get("cachedContentTokenCount", 0))
                finish = cands[0].get("finishReason", "")

            elif provider == "deepseek":
                key = cfg["DEEPSEEK_API_KEY"]
                base = (cfg.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")
                headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
                msgs = []
                if system:
                    msgs.append({"role": "system", "content": system})
                msgs.append({"role": "user", "content": prompt})
                eff_max = max(max_tokens, 16384 if reasoning_effort else max_tokens)
                if attempt > 0:
                    eff_max = min(32768, eff_max * (2 ** attempt))
                payload = {
                    "model": model,
                    "messages": msgs,
                    "max_tokens": eff_max,
                }
                if reasoning_effort:
                    payload["reasoning_effort"] = reasoning_effort
                if temperature is not None:
                    payload["temperature"] = temperature

                body = _post_json(f"{base}/chat/completions", headers, payload, timeout=timeout)
                dt = time.perf_counter() - t0
                msg = body["choices"][0]["message"]
                text = (msg.get("content") or "").strip()
                obs_model = body.get("model", model)
                u = body.get("usage", {})
                pt = int(u.get("prompt_tokens", 0))
                ct = int(u.get("completion_tokens", 0))
                cached = int(u.get("prompt_cache_hit_tokens", 0))
                rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
                finish = body["choices"][0].get("finish_reason", "")
            elif provider == "local_openai":
                base = (cfg.get("LOCAL_OPENAI_BASE_URL") or "http://127.0.0.1:8080/v1").rstrip("/")
                headers = {"Authorization": "Bearer local", "Content-Type": "application/json"}
                msgs = []
                if system:
                    msgs.append({"role": "system", "content": system})
                msgs.append({"role": "user", "content": prompt})
                payload = {
                    "model": model,
                    "messages": msgs,
                    "max_tokens": max_tokens,
                }
                if reasoning_effort:
                    payload["reasoning_effort"] = reasoning_effort
                if reasoning_budget_tokens is not None:
                    payload["reasoning_budget_tokens"] = reasoning_budget_tokens
                if temperature is not None:
                    payload["temperature"] = temperature
                if top_p is not None:
                    payload["top_p"] = top_p
                if seed is not None:
                    payload["seed"] = seed

                body = _post_json(f"{base}/chat/completions", headers, payload, timeout=timeout)
                dt = time.perf_counter() - t0
                msg = body["choices"][0]["message"]
                text = (msg.get("content") or "").strip()
                obs_model = body.get("model", model)
                u = body.get("usage", {})
                pt = int(u.get("prompt_tokens", 0))
                ct = int(u.get("completion_tokens", 0))
                cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
                finish = body["choices"][0].get("finish_reason", "")
            else:
                raise ValueError(f"Unsupported provider: {provider}")

            cost = budget.record(model, pt, ct, cached, rt) if budget is not None else estimate_cost_usd(model, pt, ct, cached)
            if not text:
                raise ValueError(f"Empty content returned (finish={finish}, ct={ct}, rt={rt})")

            parsed = extract_json_object(text) if expect_json else None
            return {
                "provider": provider,
                "requested_model": model,
                "observed_model": obs_model,
                "text": text,
                "parsed": parsed,
                "latency_s": round(dt, 3),
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cached_tokens": cached,
                "reasoning_tokens": rt,
                "cost_usd": round(cost, 6),
                "finish_reason": finish,
            }

        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:300]
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if e.code in (400, 401, 402, 403, 404):
                # Do not retry permanent client/auth/billing errors except JSON format 400
                if e.code != 400:
                    raise last_err
            sleep_s = min(30, 2 ** (attempt + 1))
            time.sleep(sleep_s)
        except Exception as e:
            last_err = e
            sleep_s = min(20, 2 ** attempt)
            time.sleep(sleep_s)

    raise RuntimeError(f"call_llm failed after {max_retries} retries ({provider}/{model}): {last_err}")
