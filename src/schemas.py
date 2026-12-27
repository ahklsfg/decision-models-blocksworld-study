"""Common result records shared by every provider."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

LABELS = "ABCDEFGHIJKL"


@dataclass
class ChatResult:
    text: str = ""
    provider: str = ""
    model_requested: str = ""
    model_returned: str = ""
    usage: dict = field(default_factory=dict)
    cost_estimated: Optional[float] = None
    cost_actual: Optional[float] = None
    latency_s: float = 0.0
    attempts: int = 1
    top_logprobs: Optional[list] = None  # first output token: [{token, logprob}]
    finish_reason: Optional[str] = None   # "length" means the answer was cut off by max_tokens
    raw: Any = None
    error: Optional[str] = None

    def to_dict(self):
        return asdict(self)


@dataclass
class DecisionResult:
    selected: Optional[str] = None            # option label, or None on failure
    probabilities: Optional[dict] = None      # label -> probability, if available
    confidence: Optional[float] = None
    allowed_mass: Optional[float] = None      # logprob judge: mass on labels before normalising
    provider: str = ""
    model_requested: str = ""
    model_returned: str = ""
    usage: dict = field(default_factory=dict)
    cost_estimated: Optional[float] = None
    cost_actual: Optional[float] = None
    latency_s: float = 0.0
    raw_prompt: Any = None
    raw_response: Any = None
    error: Optional[str] = None               # API/transport failure: not cached
    parse_failure: Optional[str] = None       # model answered but unusably: cached as a failure
    finish_reason: Optional[str] = None       # chat evaluators: "length" means truncated by max_tokens

    def to_dict(self):
        return asdict(self)


class ProviderUnavailable(RuntimeError):
    """A backend or capability (e.g. logprobs) is not available."""
