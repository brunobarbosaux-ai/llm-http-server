#!/usr/bin/env python3
"""Strycast UI — Napkin-style dashboard + chat in front of llama-swap/Strycast.

Fork example (`brunobarbosaux-ai/llm-http-server`): wraps the `llm-http-server` package with a
small engine adapter that proxies generation to llama-swap (`/v1/chat/completions`), reads live
state from `/running` + `/v1/models`, tokenizes through Gufo when available, and switches models
through llama-swap's `/upstream/<model>/` loader.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Iterator

from llm_http_server.app import add_options, options_from, run
from llm_http_server.contract import (
    Brand, Capabilities, Composition, Engine, Event, InvalidRequest,
    ModelSwitchError, Request, State,
)
from llm_http_server.metrics.linux_readers import AmdSysfsReader, LinuxHostReader

LLAMA_SWAP = os.environ.get("STRYCAST_LLAMA_SWAP", "http://127.0.0.1:8005").rstrip("/")
GUFO = os.environ.get("STRYCAST_GUFO", "http://127.0.0.1:11284").rstrip("/")
BRAND = Brand(
    name="STRYCAST",
    letter="S",
    storage_prefix="strycast",
    extension_key="x_strycast",
    token_variables=("STRYCAST_UI_TOKEN", "STRYCAST_API_TOKEN", "HTTP_SERVE_API_TOKEN"),
)
DEFAULT_CONTEXT = 262144
EXCLUDED_CAPS = ("image_generation", "image_to_image", "audio_speech", "audio_transcriptions",
                 "embeddings", "reranker", "video_generation")


def _request_json(path: str, method: str = "GET", body: dict | None = None,
                  timeout: float = 5.0) -> tuple[int, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(LLAMA_SWAP + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            try:
                return resp.status, json.loads(raw.decode("utf-8")) if raw else None
            except ValueError:
                return resp.status, raw.decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            return error.code, json.loads(raw.decode("utf-8")) if raw else None
        except ValueError:
            return error.code, raw.decode("utf-8", "replace")


def _is_chat_model(model: dict[str, Any]) -> bool:
    caps = model.get("capabilities") or {}
    if any(caps.get(key) for key in EXCLUDED_CAPS):
        return False
    arch = model.get("architecture") or {}
    out = arch.get("output_modalities")
    if out and "text" not in out:
        return False
    return bool(model.get("id"))


def _gufo_token_count(text: str) -> int | None:
    """Ask the active Gufo/Strycast engine for an exact token count, or None on failure."""
    if not text:
        return 0
    request = urllib.request.Request(
        GUFO + "/tokenize",
        data=json.dumps({"content": text}, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=2.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
        tokens = payload.get("tokens") if isinstance(payload, dict) else None
        if isinstance(tokens, list):
            return len(tokens)
    except Exception:
        pass
    return None


def _gufo_get(path: str, timeout: float = 1.5) -> Any:
    """GET a JSON document from the active Gufo/Strycast engine."""
    request = urllib.request.Request(GUFO + path, headers={"Accept": "application/json"}, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw.decode("utf-8")) if raw else None


def _gufo_metrics(timeout: float = 1.5) -> dict[str, float]:
    """Read the Gufo/llama.cpp counters used by the dashboard cards."""
    request = urllib.request.Request(GUFO + "/metrics", headers={"Accept": "text/plain"}, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode("utf-8", "replace")
    wanted = {
        "gufo_prefix_cache_hits_total",
        "gufo_prefix_cache_queries_total",
        "llamacpp:prompt_tokens_cached_total",
    }
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, rest = line.partition(" ")
        if name in wanted:
            try:
                values[name] = float(rest.strip())
            except ValueError:
                pass
    return values


def _find_resident_pid(model: str) -> int | None:
    """Find the host PID of the Gufo process serving ``model`` (None when not visible)."""
    if not model:
        return None
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    marker = b"--served-model-name"
    wanted = model.encode("utf-8")
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as handle:
                parts = handle.read().split(b"\0")
        except OSError:
            continue
        if not any(b"gufo" in part for part in parts) or marker not in parts:
            continue
        index = parts.index(marker)
        if index + 1 < len(parts) and parts[index + 1] == wanted:
            return int(entry)
    return None


def _label_context(context: int) -> str:
    return f"1 slot × {context:,} tokens"


class LlamaSwapEngine(Engine):
    """Engine adapter: generates through llama-swap, reports Strycast/llama-swap state."""

    capabilities = Capabilities(
        slots=1,
        max_context=DEFAULT_CONTEXT,
        media=frozenset(),
        parameters=frozenset({"top_p", "top_k", "min_p", "seed", "presence_penalty", "ignore_eos"}),
        default_thinking=True,
        thinking_efforts=("high", "medium", "low"),
        default_max_tokens=16384,
        max_output_tokens=32000,
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models_ts = 0.0
        self._models: list[dict[str, Any]] = []
        self._running_ts = 0.0
        self._running: dict[str, Any] | None = None
        self._current: dict[str, Any] | None = None
        self._context_used = 0
        self._last_model = "qwen4-35b-a3b"
        self._last_error: str | None = None
        self._slots_ts = 0.0
        self._slots: list[dict[str, Any]] = []
        self._last_slot: dict[str, Any] | None = None
        self._last_slot_ts = 0.0
        self._cache_ts = 0.0
        self._cache_metrics: dict[str, float] = {}
        self._pid_ts = 0.0
        self._pid_model: str | None = None
        self._pid: int | None = None
        self._cache_reuses = 0
        self._cache_reused_tokens = 0
        self._cache_last_task: tuple[int, Any] | None = None
        self._cache_last_prompt: int | None = None
        self._cache_last_reused: int | None = None
        self._cache_last_time: float | None = None

    # ---------- llama-swap snapshots ----------

    def chat_models(self, force: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            if not force and now - self._models_ts < 5.0:
                return [dict(m) for m in self._models]
        try:
            status, data = _request_json("/v1/models", timeout=4.0)
            if status == 200 and isinstance(data, dict):
                entries = []
                for raw in data.get("data") or []:
                    if not _is_chat_model(raw):
                        continue
                    ctx = raw.get("context_length") or raw.get("context_window") or DEFAULT_CONTEXT
                    entries.append({
                        "id": raw["id"],
                        "name": raw.get("name") or raw["id"],
                        "description": raw.get("description") or "",
                        "context": int(ctx),
                        "loaded": (raw.get("status") or {}).get("value") == "loaded",
                        "vision": bool((raw.get("capabilities") or {}).get("vision")),
                    })
                entries.sort(key=lambda m: m["id"])
                with self._lock:
                    self._models = entries
                    self._models_ts = time.monotonic()
                return [dict(m) for m in entries]
        except Exception as error:
            with self._lock:
                self._last_error = f"llama-swap /v1/models: {error}"
        with self._lock:
            return [dict(m) for m in self._models]

    def _running_snapshot(self, force: bool = False) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            if not force and now - self._running_ts < 0.3:
                return dict(self._running) if self._running else None
        snapshot = None
        try:
            chat_ids = {model["id"] for model in self.chat_models()}
            status, data = _request_json("/running", timeout=3.0)
            if status == 200 and isinstance(data, dict):
                running = data.get("running") or []
                candidates: list[dict[str, Any]] = []
                for wanted_state in ("ready", "starting", "stopping"):
                    for entry in running:
                        if not isinstance(entry, dict) or entry.get("state") != wanted_state:
                            continue
                        model_id = entry.get("model") or entry.get("id")
                        if model_id and model_id in chat_ids:
                            candidates.append(entry)
                    if candidates:
                        break
                active = None
                if candidates:
                    with self._lock:
                        last_model = self._last_model
                    active = next((r for r in candidates
                                   if (r.get("model") or r.get("id")) == last_model), candidates[0])
                if active:
                    snapshot = {
                        "model": active.get("model") or active.get("id"),
                        "state": active.get("state") or "unknown",
                        "name": active.get("name") or active.get("model"),
                        "description": active.get("description") or "",
                    }
            with self._lock:
                self._running = snapshot
                self._running_ts = time.monotonic()
                if snapshot and snapshot.get("model"):
                    if snapshot["model"] != self._last_model:
                        self._cache_reuses = 0
                        self._cache_reused_tokens = 0
                        self._cache_last_task = None
                        self._cache_last_prompt = None
                        self._cache_last_reused = None
                        self._cache_last_time = None
                    self._last_model = snapshot["model"]
                self._last_error = None
        except Exception as error:
            with self._lock:
                self._running = None
                self._running_ts = time.monotonic()
                self._last_error = f"llama-swap /running: {error}"
        with self._lock:
            return dict(snapshot) if snapshot else None

    def _slots_snapshot(self, force: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            if not force and now - self._slots_ts < 0.2:
                return [dict(slot) for slot in self._slots]
        slots: list[dict[str, Any]] = []
        try:
            data = _gufo_get("/slots", timeout=1.0)
            if isinstance(data, list):
                slots = [slot for slot in data if isinstance(slot, dict)]
        except Exception:
            slots = []
        with self._lock:
            self._slots = slots
            self._slots_ts = time.monotonic()
        return [dict(slot) for slot in slots]

    def _active_slot(self) -> dict[str, Any] | None:
        for slot in self._slots_snapshot():
            if slot.get("is_processing") is True or (slot.get("id_task", -1) not in (-1, None)
                                                     and slot.get("state") not in (0, None)):
                with self._lock:
                    self._last_slot = dict(slot)
                    self._last_slot_ts = time.monotonic()
                return slot
        # Gufo zeroes the slot as soon as the request ends. Keep the last active snapshot briefly so the 1 s
        # throughput sampler can still read the final counters and measured rates of a short request.
        with self._lock:
            if self._last_slot is not None and time.monotonic() - self._last_slot_ts < 1.5:
                return dict(self._last_slot)
        return None

    def _cache_snapshot(self, force: bool = False) -> dict[str, float] | None:
        now = time.monotonic()
        with self._lock:
            if not force and now - self._cache_ts < 1.0:
                return dict(self._cache_metrics) if self._cache_metrics else None
        try:
            values = _gufo_metrics()
        except Exception:
            values = None
        with self._lock:
            if values is not None:
                self._cache_metrics = values
                self._cache_ts = time.monotonic()
            return dict(self._cache_metrics) if self._cache_metrics else None

    def _resident_pid(self, model: str) -> int | None:
        now = time.monotonic()
        with self._lock:
            if self._pid_model == model and now - self._pid_ts < 5.0:
                return self._pid
        pid = _find_resident_pid(model)
        with self._lock:
            self._pid_model = model
            self._pid = pid
            self._pid_ts = time.monotonic()
        return pid

    def invalidate(self) -> None:
        with self._lock:
            self._models_ts = 0.0
            self._running_ts = 0.0
            self._slots_ts = 0.0
            self._last_slot = None
            self._last_slot_ts = 0.0
            self._cache_ts = 0.0
            self._pid_ts = 0.0
            self._cache_reuses = 0
            self._cache_reused_tokens = 0
            self._cache_last_task = None
            self._cache_last_prompt = None
            self._cache_last_reused = None
            self._cache_last_time = None

    # ---------- Engine API ----------

    def check_request(self, request: Request) -> None:
        if not isinstance(request.get("messages"), list) or not request["messages"]:
            raise InvalidRequest("invalid_content", "The request needs at least one message.")

    def count_tokens(self, request: Request) -> int:
        pieces: list[str] = [str(request.get("system") or "")]
        for message in request.get("messages") or []:
            content = message.get("content")
            if isinstance(content, str):
                pieces.append(content)
            elif isinstance(content, list):
                pieces.extend(str(part.get("text") or "") for part in content if isinstance(part, dict))
            if message.get("tool_calls"):
                pieces.append(json.dumps(message["tool_calls"], ensure_ascii=False))
        if request.get("tools"):
            pieces.append(json.dumps(request["tools"], ensure_ascii=False))
        text = "\n".join(pieces)
        exact = _gufo_token_count(text)
        if exact is not None:
            return max(1, exact + 8 * (len(request.get("messages") or []) + 1))
        return max(1, int(len(text) / 3.6) + 8 * (len(request.get("messages") or []) + 1))

    def sampling_defaults(self, thinking: bool) -> dict[str, float | int]:
        return {"temperature": 1.0 if thinking else 0.7}

    def start_engine(self) -> dict[str, Any]:
        try:
            status, _ = _request_json("/health", timeout=3.0)
            if status == 200:
                return {"phase": "ready"}
            return {"phase": "deferred", "reason": f"llama-swap /health answered {status}"}
        except Exception as error:
            return {"phase": "deferred", "reason": f"llama-swap unreachable: {error}"}

    def state(self) -> State:
        with self._lock:
            current = dict(self._current) if self._current else None
            context_used = self._context_used
            last_error = self._last_error
            last_model = self._last_model
        running = self._running_snapshot()
        models = self.chat_models()
        active_id = (running or {}).get("model") or last_model
        info = next((m for m in models if m["id"] == active_id), None)
        if info is None and models:
            loaded = next((m for m in models if m.get("loaded")), None)
            if loaded:
                info = loaded
                active_id = loaded["id"]
        if info:
            model_id = info["id"]
            model_name = info["name"]
            context = info["context"]
        else:
            model_id = active_id
            model_name = active_id
            context = DEFAULT_CONTEXT
        slot = self._active_slot()
        if current is None and slot is not None:
            # Production traffic bypassing this UI still shows up in Gufo's slots: publish it as the current
            # request so /api/metrics live_throughput and the dashboard charts cover every client of the engine.
            slot_id = slot.get("id", 0)
            task_id = slot.get("id_task", slot.get("task_id"))
            current = {
                "id": f"gufo-slot{slot_id}-task{task_id}",
                "model": slot.get("model") or model_id,
                "tokens": 0,
                "output_tokens": 0,
                "phase": "reading",
                "progress": None,
            }
        if current:
            if slot:
                current = dict(current)
                cache_tokens = slot.get("n_prompt_tokens_cache")
                processed = slot.get("n_prompt_tokens_processed")
                prompt_total = slot.get("n_prompt_tokens")
                base = int(cache_tokens) if isinstance(cache_tokens, (int, float)) and not isinstance(cache_tokens, bool) else 0
                if isinstance(processed, (int, float)) and not isinstance(processed, bool):
                    processed = max(0, int(processed))
                    current["base"] = base
                    current["consumed"] = base + processed
                else:
                    processed = None
                if isinstance(prompt_total, (int, float)) and not isinstance(prompt_total, bool) and prompt_total > 0:
                    current["tokens"] = int(prompt_total)
                    slot_active = (slot.get("is_processing") is True
                                   or (slot.get("id_task", slot.get("task_id", -1)) not in (-1, None)
                                       and slot.get("state") not in (0, None)))
                    if slot_active and isinstance(cache_tokens, (int, float)) and not isinstance(cache_tokens, bool):
                        task_key = (int(slot.get("id", 0)), slot.get("id_task", slot.get("task_id")))
                        with self._lock:
                            if task_key != self._cache_last_task:
                                self._cache_last_task = task_key
                                self._cache_last_time = time.time()
                            self._cache_last_prompt = int(prompt_total)
                            self._cache_last_reused = max(0, int(cache_tokens))
                prompt_ms = slot.get("prompt_ms")
                if (isinstance(processed, int) and processed > 0 and isinstance(prompt_ms, (int, float))
                        and not isinstance(prompt_ms, bool) and prompt_ms > 0):
                    # Gufo reports the prefill duration in ms once the prefill is done, so short prefills that
                    # finish between two sampler ticks still get their measured rate.
                    current["prefill_tok_s"] = processed / (float(prompt_ms) / 1000.0)
                next_tokens = slot.get("next_token")
                decoded = None
                if isinstance(next_tokens, list) and next_tokens and isinstance(next_tokens[0], dict):
                    decoded = next_tokens[0].get("n_decoded")
                if isinstance(decoded, (int, float)) and not isinstance(decoded, bool):
                    current["output_tokens"] = int(decoded)
                    if int(decoded) > 0:
                        current["phase"] = "generating"
                        current["progress"] = None
                        predicted_ms = slot.get("predicted_ms")
                        if (isinstance(predicted_ms, (int, float)) and not isinstance(predicted_ms, bool)
                                and predicted_ms > 0):
                            current["decode_tok_s"] = int(decoded) / (float(predicted_ms) / 1000.0)
                    else:
                        current["phase"] = "reading"
                        if processed is not None and isinstance(prompt_total, (int, float)) and prompt_total > 0:
                            denom = max(int(prompt_total) - base, 1)
                            current["progress"] = min(1.0, processed / denom)
            phase = current.get("phase") or "reading"
            state_name = "reading" if phase == "reading" else "generating"
        else:
            state_name = "error" if last_error else "idle"

        result: State = {
            "state": state_name,
            "context_used": context_used,
            "max_context": context,
            "current_request": current,
            "model": model_id,
            "model_name": model_name,
            "active_model": {
                "id": model_id,
                "name": model_name,
                "description": (info or {}).get("description") or (running or {}).get("description") or "",
            },
            "engine_version": "llama-swap/Strycast (Gufo)",
        }

        cache_values = self._cache_snapshot()
        if cache_values is not None and any(
                key in cache_values for key in ("gufo_prefix_cache_hits_total", "gufo_prefix_cache_queries_total",
                                               "llamacpp:prompt_tokens_cached_total")):
            queried = cache_values.get("gufo_prefix_cache_queries_total")
            with self._lock:
                local_reused = self._cache_reused_tokens
                last_prompt = self._cache_last_prompt
                last_reused = self._cache_last_reused
                last_time = self._cache_last_time
            hits = cache_values.get("gufo_prefix_cache_hits_total")
            if hits is None:
                hits = cache_values.get("llamacpp:prompt_tokens_cached_total")
            if hits is None:
                hits = float(local_reused)
            cache: dict[str, Any] = {
                "available": True,
                "mode": "session",
                "mode_label": "Gufo session prefix cache",
                "origin": "Gufo session prefix cache",
                "reason": None,
                "reused_tokens": int(hits),
            }
            if queried is not None:
                cache["queried_tokens"] = int(queried)
            if last_prompt is not None and last_reused is not None:
                cache["last_prompt_tokens"] = int(last_prompt)
                cache["last_reused_tokens"] = int(last_reused)
                if last_time is not None:
                    cache["last_request_time"] = float(last_time)
            result["prefix_cache"] = cache

        pid = self._resident_pid(model_id)
        if running and running.get("model") == model_id and running.get("state") == "ready":
            session = "ready"
        elif running and running.get("model") == model_id and running.get("state") == "starting":
            session = "preparing"
        elif (info or {}).get("loaded"):
            session = "ready"
        else:
            session = "absent"
        result["real_engine"] = {
            "resident_pid": pid,
            "resident_model": model_id if (pid is not None or session in ("ready", "preparing")) and model_id else None,
            "resident_worker": "Gufo",
            "resident_check": "process",
            "contaminated": False if pid is not None else None,
            "session": session,
            "last_error": last_error,
        }
        if last_error:
            result["message"] = last_error
        return result

    def model_metadata(self) -> State:
        return self.state()

    # ---------- generation ----------

    def _build_body(self, request: Request, model: str) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if request.get("system"):
            messages.append({"role": "system", "content": request["system"]})
        for message in request.get("messages") or []:
            role = message.get("role")
            content = message.get("content", "")
            if isinstance(content, list):
                content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
            item: dict[str, Any] = {"role": role, "content": content}
            if role == "assistant" and message.get("tool_calls"):
                calls = []
                for call in message["tool_calls"]:
                    calls.append({
                        "id": call.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": call.get("name") or "",
                            "arguments": json.dumps(call.get("arguments") or {}, ensure_ascii=False),
                        },
                    })
                item["tool_calls"] = calls
                if not content:
                    item["content"] = None
            if role == "tool":
                item["tool_call_id"] = message.get("tool_call_id")
            messages.append(item)

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": int(request.get("max_tokens") or self.capabilities.default_max_tokens),
        }
        for name in ("temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty"):
            if request.get(name) is not None:
                body[name] = request[name]
        if request.get("stop"):
            body["stop"] = request["stop"]
        if request.get("ignore_eos"):
            body["ignore_eos"] = True
        if request.get("tools"):
            body["tools"] = request["tools"]
        choice = request.get("tool_choice")
        if isinstance(choice, dict):
            if choice.get("type") == "required":
                body["tool_choice"] = "required"
            elif choice.get("type") == "specific" and choice.get("name"):
                body["tool_choice"] = {"type": "function", "function": {"name": choice["name"]}}
        if request.get("single_call"):
            body["parallel_tool_calls"] = False
        variables = request.get("template_variables") or {}
        kwargs = {key: variables[key] for key in ("enable_thinking", "reasoning_effort") if key in variables}
        if kwargs:
            body["chat_template_kwargs"] = kwargs
        return body

    def generate(self, request: Request) -> Iterator[Event]:
        req_id = str(request.get("id") or f"req-{uuid.uuid4().hex[:10]}")
        prompt_est = self.count_tokens(request)
        active = self._running_snapshot(force=True)
        model = (active or {}).get("model") or self._last_model
        body = self._build_body(request, model)

        with self._lock:
            self._current = {"id": req_id, "model": model, "tokens": prompt_est, "output_tokens": 0,
                             "phase": "reading", "progress": None}
        started = time.monotonic()
        first_delta: float | None = None
        resp = None
        try:
            yield {"type": "start", "id": req_id, "prompt_tokens": prompt_est, "reused_tokens": 0}
            yield {"type": "phase", "phase": "reading", "progress": 0.0}
            req = urllib.request.Request(
                LLAMA_SWAP + "/v1/chat/completions",
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
                method="POST",
            )
            try:
                resp = urllib.request.urlopen(req, timeout=300)
            except urllib.error.HTTPError as error:
                raw = error.read()
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                    message = ((parsed.get("error") or {}).get("message") if isinstance(parsed.get("error"), dict)
                               else parsed.get("error") or parsed.get("message")) or raw.decode("utf-8", "replace")
                except Exception:
                    message = raw.decode("utf-8", "replace") or f"HTTP {error.code}"
                yield {"type": "error", "message": f"llama-swap/Strycast: {message}"}
                return

            usage: dict[str, Any] = {}
            timings: dict[str, Any] = {}
            gufo: dict[str, Any] = {}
            finish_reason: str | None = None
            thinking_chunks = 0
            text_chunks = 0
            tool_calls: dict[int, dict[str, Any]] = {}
            generating = False

            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    continue
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                    if isinstance(usage.get("timings"), dict):
                        timings = usage["timings"]
                    if isinstance(usage.get("gufo"), dict):
                        gufo = usage["gufo"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    if delta.get("reasoning_content"):
                        if first_delta is None:
                            first_delta = time.monotonic()
                        if not generating:
                            generating = True
                            with self._lock:
                                if self._current is not None:
                                    self._current["phase"] = "generating"
                            yield {"type": "phase", "phase": "generating"}
                        thinking_chunks += 1
                        with self._lock:
                            if self._current is not None:
                                self._current["output_tokens"] = thinking_chunks + text_chunks
                        yield {"type": "thinking", "delta": delta["reasoning_content"]}
                    if delta.get("content"):
                        if first_delta is None:
                            first_delta = time.monotonic()
                        if not generating:
                            generating = True
                            with self._lock:
                                if self._current is not None:
                                    self._current["phase"] = "generating"
                            yield {"type": "phase", "phase": "generating"}
                        text_chunks += 1
                        with self._lock:
                            if self._current is not None:
                                self._current["output_tokens"] = thinking_chunks + text_chunks
                        yield {"type": "text", "delta": delta["content"]}
                    if delta.get("tool_calls"):
                        if first_delta is None:
                            first_delta = time.monotonic()
                        for part in delta["tool_calls"]:
                            index = int(part.get("index") or 0)
                            acc = tool_calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                            if part.get("id"):
                                acc["id"] = part["id"]
                            fn = part.get("function") or {}
                            if fn.get("name"):
                                acc["name"] = fn["name"] if not acc["name"] else acc["name"] + fn["name"]
                            if fn.get("arguments"):
                                acc["arguments"] += fn["arguments"]

            for index in sorted(tool_calls):
                acc = tool_calls[index]
                if not acc["name"]:
                    continue
                try:
                    arguments = json.loads(acc["arguments"] or "{}")
                except ValueError:
                    arguments = {}
                if not isinstance(arguments, dict):
                    arguments = {}
                call_id = acc["id"] or uuid.uuid4().hex[:12]
                if call_id.startswith("call_"):
                    call_id = call_id[5:]
                yield {"type": "tool_call", "id": call_id, "name": acc["name"], "arguments": arguments}

            now = time.monotonic()
            prompt_tokens = int(usage.get("prompt_tokens") or prompt_est)
            out_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n")
                             or max(thinking_chunks + text_chunks, 1))
            details = usage.get("prompt_tokens_details") or {}
            reused = int(details.get("cached_tokens") or usage.get("cached_tokens") or timings.get("cache_n") or 0)

            metrics: dict[str, Any] = {}
            prefill = timings.get("prompt_per_second") or usage.get("prompt_tokens_per_second")
            decode = timings.get("predicted_per_second") or usage.get("completion_tokens_per_second")
            ttft = gufo.get("ttft_ms")
            if ttft is None and first_delta is not None:
                ttft = (first_delta - started) * 1000.0
            values = {
                "prefill_tok_s": prefill,
                "decode_tok_s": decode,
                "ttft_ms": ttft,
                "time_per_token_ms": timings.get("predicted_per_token_ms"),
                "duration_ms": (now - started) * 1000.0,
            }
            for key, value in values.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metrics[key] = float(value)
            draft = usage.get("draft_tokens") or timings.get("draft_n") or gufo.get("draft_tokens")
            accepted = (usage.get("draft_tokens_accepted") or timings.get("draft_n_accepted")
                        or gufo.get("draft_tokens_accepted"))
            if isinstance(draft, (int, float)) and draft > 0 and isinstance(accepted, (int, float)):
                metrics["mtp_acceptance"] = float(accepted) / float(draft)
            engram = gufo.get("engram_misses")
            if isinstance(engram, (int, float)):
                metrics["engram_misses"] = float(engram)

            reason = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_call",
                      "function_call": "tool_call"}.get(finish_reason or "stop", "end_turn")
            with self._lock:
                self._context_used = prompt_tokens + out_tokens
                if reused > 0:
                    self._cache_reuses += 1
                    self._cache_reused_tokens += reused
            yield {
                "type": "end",
                "reason": reason,
                "output_tokens": out_tokens,
                "usage": {"input_tokens": prompt_tokens, "reused_tokens": reused},
                "metrics": metrics,
            }
        except Exception as error:
            yield {"type": "error", "message": f"llama-swap/Strycast: {error}"}
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            with self._lock:
                if self._current is not None and self._current.get("id") == req_id:
                    self._current = None
                    self._last_slot = None
                    self._last_slot_ts = 0.0


class LlamaSwapSwitch:
    """Model catalog and switch controller backed by llama-swap."""

    enabled = True
    timeout_s = 300.0

    def __init__(self, engine: LlamaSwapEngine) -> None:
        self.engine = engine
        self._control = None
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "in_progress": False, "phase": "idle", "model": None, "profile": None,
            "profile_label": None, "production": None, "label": None, "error": None,
            "updated_at": None,
        }

    def bind(self, control: Any) -> None:
        self._control = control

    def refuse_model(self, model: str, state: State) -> str | None:
        if not model or model == state.get("model"):
            return None
        models = self.engine.chat_models()
        if not models:
            return None
        if any(m["id"] == model for m in models):
            return None
        return f"Model '{model}' is not served here; available text models: {', '.join(m['id'] for m in models)}"

    def active_profile(self, state: State) -> dict[str, Any]:
        context = int(state.get("max_context") or DEFAULT_CONTEXT)
        model = state.get("model")
        return {"id": f"1x{context}", "slots": 1, "context": context,
                "label": _label_context(context), "production": model, "cataloged": True}

    def catalog(self, state: State) -> list[dict[str, Any]]:
        active_id = state.get("model")
        items = []
        for model in self.engine.chat_models():
            context = int(model.get("context") or DEFAULT_CONTEXT)
            active = model["id"] == active_id
            profile = {
                "id": f"1x{context}", "slots": 1, "context": context,
                "label": _label_context(context), "production": model["id"],
                "switchable": True, "on_trial": False, "default": True, "active": active,
            }
            items.append({
                "id": model["id"], "name": model["name"], "description": model.get("description") or "",
                "owned_by": "llama-swap", "active": active, "available": True,
                "max_context": context, "slots": 1, "profiles": [profile],
                "active_profile": profile["id"] if active else None,
            })
        items.sort(key=lambda m: (not m["active"], m["id"]))
        return items

    def openai_models(self, state: State) -> list[dict[str, Any]]:
        active_id = state.get("model")
        entries = self.engine.chat_models()
        entries.sort(key=lambda m: (m["id"] != active_id, m["id"]))
        return [{"id": m["id"], "object": "model", "created": 0, "owned_by": "llama-swap",
                 "name": m["name"], "active": m["id"] == active_id} for m in entries]

    def switch_state(self, state: State) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def context_hint(self, state: State, tokens: int) -> str:
        return ""

    def _update(self, **changes: Any) -> None:
        with self._lock:
            self._state.update(changes)
            self._state["updated_at"] = time.time()

    def request_switch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not isinstance(body, dict) or not isinstance(body.get("model"), str) or not body["model"].strip():
            raise ModelSwitchError(400, 'Invalid JSON body; send {"model": "<model id>"}.')
        target = body["model"].strip()
        models = self.engine.chat_models(force=True)
        if not any(m["id"] == target for m in models):
            raise ModelSwitchError(400, f"Model '{target}' is not in the text catalog; available: "
                                   f"{', '.join(m['id'] for m in models) or 'none'}.")
        context = next((int(m.get("context") or DEFAULT_CONTEXT) for m in models if m["id"] == target),
                       DEFAULT_CONTEXT)
        profile_id = f"1x{context}"
        label_ctx = _label_context(context)
        state = self._control.state()
        if state.get("model") == target:
            return 200, {"already_active": True, "accepted": False, "in_progress": False,
                         "model": target, "production": target, "profile": profile_id,
                         "profile_label": label_ctx}
        with self._lock:
            if self._state.get("in_progress"):
                raise ModelSwitchError(409, f"A model switch to {self._state.get('model')} is already in progress.")
            busy = (state.get("state") not in ("idle", "error") or state.get("queue") or state.get("in_flight")
                    or state.get("current_request") is not None)
            if busy or not self._control.reserve_switch():
                raise ModelSwitchError(409, "The engine is busy: wait for running and queued requests to finish "
                                       "before switching models.")
            label = f"switch-{int(time.time())}-{target}"
            self._state = {
                "in_progress": True, "phase": "preparing", "model": target, "profile": profile_id,
                "profile_label": label_ctx, "production": target, "label": label, "error": None,
                "updated_at": time.time(),
            }
        threading.Thread(target=self._run_switch, args=(target, label), daemon=True, name="switch-model").start()
        return 202, {"accepted": True, "in_progress": True, "label": label, "model": target,
                     "production": target, "profile": profile_id, "profile_label": label_ctx}

    def _run_switch(self, target: str, label: str) -> None:
        try:
            self._update(phase="installing_target", error=None)
            quoted = urllib.parse.quote(target, safe="")
            status, data = _request_json(f"/upstream/{quoted}/", timeout=self.timeout_s)
            if status >= 400:
                detail = data.get("error") if isinstance(data, dict) else data
                raise RuntimeError(f"llama-swap answered {status} while loading {target}: {detail}")
            self._update(phase="starting_target")
            deadline = time.time() + self.timeout_s
            ready = False
            while time.time() < deadline:
                running = self.engine._running_snapshot(force=True)
                if running and running.get("model") == target and running.get("state") == "ready":
                    ready = True
                    break
                time.sleep(1.0)
            if not ready:
                raise RuntimeError(f"timed out after {int(self.timeout_s)} s waiting for {target} to become ready")
            self.engine.invalidate()
            self.engine._running_snapshot(force=True)
            self._update(in_progress=False, phase="done", error=None, model=target)
        except Exception as error:
            self._update(in_progress=False, phase="error", error=str(error))
        finally:
            self._control.release_switch()


def build_parser() -> Any:
    import argparse
    parser = argparse.ArgumentParser(prog="strycast-ui", description="Napkin-style dashboard and chat for Strycast.")
    add_options(parser, os.environ.get("STRYCAST_METRICS_DB", "strycast-ui-metrics.sqlite"))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    engine = LlamaSwapEngine()
    switch = LlamaSwapSwitch(engine)
    composition = Composition(
        brand=BRAND,
        engine=engine,
        switch=switch,
        readers=(AmdSysfsReader(), LinuxHostReader()),
    )
    return run(composition, options_from(args))


if __name__ == "__main__":
    raise SystemExit(main())
