"""OpenCode Go chat backend (OpenAI-compatible).

Verified against https://opencode.ai/docs/console/go/ on 2026-11-12:
- endpoint  https://opencode.ai/inference/go/openai/v1/chat/completions
- model ids deepseek-v4.1-flash, deepseek-v4-pro, glm-5.3-flash, glm-5.3
- the docs ask clients to identify themselves with their own user agent and
  to send a stable x-opencode-session header. This client does both, honestly:
  it does not pretend to be a coding agent.
- logprobs support is NOT documented; the smoke test checks it.
Subscription usage has no per-request price, so no budget guard is attached;
tokens and request counts are still recorded on every result.
"""
from __future__ import annotations

import uuid
from pathlib import Path

from .base import OpenAIChatBackend

USER_AGENT = "decision-research-pilot/0.1 (student research harness; python-requests)"


def stable_session_id(results_dir) -> str:
    path = Path(results_dir) / "opencode_session.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    sid = str(uuid.uuid4())
    path.write_text(sid, encoding="utf-8")
    return sid


def make_opencode_backend(cfg, model: str, results_dir, http_post=None) -> OpenAIChatBackend:
    return OpenAIChatBackend(
        name="opencode-go",
        base_url=cfg.opencode_base_url,
        api_key=cfg.opencode_api_key,
        model=model,
        timeout=getattr(cfg, "opencode_timeout_s", cfg.timeout_s),  # unrestricted reasoning can take minutes
        max_retries=cfg.max_retries,
        extra_headers={"User-Agent": USER_AGENT, "x-opencode-session": stable_session_id(results_dir)},
        http_post=http_post,
    )
