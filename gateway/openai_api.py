"""OpenAI Chat Completions shapes: request validation and response objects.

Pure functions, no I/O. Only greedy decoding exists (the 72B verifies every
token greedily), so `temperature` and `top_p` are accepted for client
compatibility and ignored; `n` must be 1. See
https://platform.openai.com/docs/api-reference/chat for the shapes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

MAX_MESSAGES = 64
MAX_CHARS = 32_000
ROLES = {"system": "system", "developer": "system", "user": "user", "assistant": "assistant"}


class BadRequest(ValueError):
    def __init__(self, message: str, param: str | None = None):
        super().__init__(message)
        self.param = param


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: list[dict]
    max_tokens: int
    stream: bool
    user: str | None = None

    @property
    def preview(self) -> str:
        last = next((m["content"] for m in reversed(self.messages) if m["role"] == "user"), "")
        return last[:160]


def parse_chat(body: object, *, default_max_tokens: int, max_tokens_limit: int) -> ChatRequest:
    if not isinstance(body, dict):
        raise BadRequest("Body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise BadRequest("'model' is required", "model")
    messages = body.get("messages")
    if not isinstance(messages, list) or not 0 < len(messages) <= MAX_MESSAGES:
        raise BadRequest(f"'messages' must be a list of 1 to {MAX_MESSAGES} messages", "messages")
    clean = []
    total = 0
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise BadRequest(f"messages[{i}] needs role system, developer, user or assistant",
                             "messages")
        content = m.get("content")
        if isinstance(content, list):  # [{"type": "text", "text": ...}] parts
            if not all(isinstance(p, dict) and p.get("type") == "text" for p in content):
                raise BadRequest("Only text content parts are supported", "messages")
            content = "".join(str(p.get("text", "")) for p in content)
        if not isinstance(content, str):
            raise BadRequest(f"messages[{i}].content must be text", "messages")
        total += len(content)
        # "developer" is the newer name for "system"; chat templates know only the latter.
        clean.append({"role": ROLES[m["role"]], "content": content})
    if total > MAX_CHARS:
        raise BadRequest(f"Messages exceed {MAX_CHARS} characters", "messages")
    # Explicit nulls mean "default", as in the OpenAI API.
    raw = body.get("max_completion_tokens")
    raw = raw if raw is not None else body.get("max_tokens")
    raw = raw if raw is not None else default_max_tokens
    if not isinstance(raw, int) or isinstance(raw, bool) or raw < 1:
        raise BadRequest("'max_tokens' must be a positive integer", "max_tokens")
    if body.get("n") not in (None, 1):
        raise BadRequest("Only n=1 is supported", "n")
    stream = body.get("stream")
    stream = False if stream is None else stream
    if not isinstance(stream, bool):
        raise BadRequest("'stream' must be a boolean", "stream")
    user = body.get("user")
    return ChatRequest(model, clean, min(raw, max_tokens_limit), stream,
                       user if isinstance(user, str) else None)


def error(message: str, kind: str, *, param: str | None = None, code: str | None = None) -> dict:
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}


def completion(session, *, created: int | None = None) -> dict:
    return {
        "id": session.id,
        "object": "chat.completion",
        "created": created or int(session.created),
        "model": session.served_model,
        "choices": [{"index": 0, "finish_reason": session.finish_reason,
                     "message": {"role": "assistant", "content": session.text}}],
        "usage": usage(session),
        "office": extras(session),
    }


def chunk(session, *, content: str | None = None, role: str | None = None,
          finish_reason: str | None = None) -> dict:
    delta = {}
    if role:
        delta["role"] = role
    if content:
        delta["content"] = content
    return {"id": session.id, "object": "chat.completion.chunk", "created": int(session.created),
            "model": session.served_model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


def usage(session) -> dict:
    prompt, completion_tokens = len(session.prompt_ids), len(session.committed)
    return {"prompt_tokens": prompt, "completion_tokens": completion_tokens,
            "total_tokens": prompt + completion_tokens}


def extras(session) -> dict:
    """Non-standard receipt fields. OpenAI clients ignore unknown keys."""
    return {
        "team": session.team,
        "served_by": sorted(session.served_by),
        "models": [{"model": m, "from_token": i} for m, i in session.models_used],
        "failovers": [{"at_token": f.at_token, "lost": list(f.lost), "gap_s": f.gap_s,
                       "plan": f.plan} for f in session.failovers],
    }


def models(names: list[str], *, owned_by: str = "office") -> dict:
    now = int(time.time())
    return {"object": "list",
            "data": [{"id": n, "object": "model", "created": now, "owned_by": owned_by}
                     for n in names]}
