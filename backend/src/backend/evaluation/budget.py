"""Call and cost limits for paid evaluation runs (AFT-040).

Before each call the ledger *reserves* that call's worst-case cost and refuses
the call if the reservation could pass a limit. Afterwards the reservation is
replaced by the cost of the reported tokens. When the tokens are unknown (the
call failed, was interrupted, or reported no usage) the whole reservation
stays charged, because the provider may have billed it. Only a *confirmed
rejection before inference* (:data:`RELEASED`) costs nothing. Every request that
was sent counts toward the call limit, rejected or not.

What the limit does and does not guarantee: input tokens are bounded by the
request's UTF-8 bytes plus an allowance for text the provider adds, and output
tokens by ``max_tokens`` (which includes thinking). The byte bound assumes
that every token covers at least one byte; the tokenizer is not public, so it is
a conservative assumption, not a proof. All amounts are estimates from list
prices. They are not the provider's bill.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType
from typing import Any

from backend.llm import (
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderRateLimitError,
    ProviderRequestError,
    TokenUsage,
)

ROLES = ("generator", "judge")
_MILLION = Decimal(1_000_000)
PROVIDER_INPUT_ALLOWANCE = 2_000
"""Input tokens added for text the provider inserts, such as the system prompt
that explains an output schema. A deliberately large allowance."""


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """USD per million tokens, for prompts up to ``max_input_tokens``."""

    input: Decimal
    output: Decimal
    cache_write_multiplier: Decimal = Decimal("1.25")
    max_input_tokens: int = 1_000_000

    def cost(self, usage: TokenUsage) -> Decimal:
        """List-price cost of reported tokens. No request enables prompt
        caching, so there are no cache writes or reads to add."""
        return (
            usage.input_tokens * self.input + usage.output_tokens * self.output
        ) / _MILLION


PRICES_VERIFIED_ON = "2026-12-30"
PRICES_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
MODEL_PRICES: Mapping[str, ModelPrice] = MappingProxyType(
    {
        # Haiku 5.5 costs five times more above 100,000 prompt tokens.
        "claude-haiku-5-5": ModelPrice(
            Decimal("0.10"), Decimal("0.50"), max_input_tokens=100_000
        ),
        "claude-sonnet-5-6": ModelPrice(Decimal("2"), Decimal("10")),
    }
)
FREE = ModelPrice(Decimal(0), Decimal(0))
"""For simulated providers only."""


RELEASED = (ProviderAuthenticationError, ProviderConfigurationError)
"""HTTP 401, 402, 403 and 404: without a valid key, account, permission or model
no inference can have started, so the reservation is released."""
REFUSED = (*RELEASED, ProviderRequestError, ProviderRateLimitError)
"""Every explicit refusal. 400 also reports a reached spend limit and 429 a
monthly spend cap, but the provider does not document whether such requests are
billed, so these two keep their reservation. Timeouts, connection and server
errors are not refusals: the model may have run."""


def refusal(error: BaseException | None) -> str | None:
    """Why the run must stop after ``error``, or ``None`` if it was no refusal.
    The refused request produced nothing, so a later session may send it again."""
    if isinstance(error, RELEASED):
        return "provider_misconfigured"
    return "provider_refused" if isinstance(error, REFUSED) else None


class BudgetExceededError(RuntimeError):
    """The next call could pass an approved limit, so it was not made."""


@dataclass(frozen=True, slots=True)
class Limits:
    max_usd: Decimal
    max_generator_calls: int
    max_judge_calls: int

    def __post_init__(self) -> None:
        if not (
            isinstance(self.max_usd, Decimal)
            and self.max_usd.is_finite()
            and self.max_usd >= 0
            and type(self.max_generator_calls) is int
            and type(self.max_judge_calls) is int
            and self.max_generator_calls >= 0
            and self.max_judge_calls >= 0
        ):
            raise ValueError("limits must be finite and not negative")

    def calls(self, role: str) -> int:
        return self.max_judge_calls if role == "judge" else self.max_generator_calls

    def as_dict(self) -> dict[str, Any]:
        return {
            "max_usd": str(self.max_usd),
            "max_generator_calls": self.max_generator_calls,
            "max_judge_calls": self.max_judge_calls,
        }


def input_token_bound(request: GenerationRequest) -> int:
    texts = [m.content for m in request.messages]
    texts += [t for t in (request.system_prompt, request.output_schema) if t]
    return sum(len(t.encode("utf-8")) for t in texts) + PROVIDER_INPUT_ALLOWANCE


def worst_case(request: GenerationRequest, price: ModelPrice) -> Decimal:
    """The most one call should cost: every input token at the cache-write rate
    (although caching is never requested) and every allowed output token."""
    tokens = input_token_bound(request)
    if tokens > price.max_input_tokens:
        raise BudgetExceededError(
            "the request could exceed the prompt size its price is known for"
        )
    return (
        tokens * price.input * price.cache_write_multiplier
        + request.max_tokens * price.output
    ) / _MILLION


class Ledger:
    """What a run has spent, across all of its sessions."""

    def __init__(self, limits: Limits) -> None:
        self.limits = limits
        self.calls = dict.fromkeys(ROLES, 0)
        self.reported = dict.fromkeys(ROLES, Decimal(0))
        """Cost of calls with known tokens."""
        self.assumed = dict.fromkeys(ROLES, Decimal(0))
        """Reservations kept for calls whose tokens are unknown."""
        self.rejected = dict.fromkeys(ROLES, 0)
        """How many of ``calls`` the provider explicitly refused."""

    @property
    def committed(self) -> Decimal:
        return sum(self.reported.values(), Decimal(0)) + sum(
            self.assumed.values(), Decimal(0)
        )

    def check(self, role: str, reservation: Decimal) -> None:
        if self.calls[role] + 1 > self.limits.calls(role):
            raise BudgetExceededError(f"the {role} call limit is reached")
        if self.committed + reservation > self.limits.max_usd:
            raise BudgetExceededError("the next call could exceed the cost limit")

    def record(
        self,
        role: str,
        *,
        cost: Decimal | None,
        reservation: Decimal,
        rejected: bool = False,
    ) -> None:
        self.calls[role] += 1
        self.rejected[role] += rejected
        if cost is None:
            self.assumed[role] += reservation
        else:
            self.reported[role] += cost

    def as_dict(self) -> dict[str, Any]:
        return {
            "limits": self.limits.as_dict(),
            "calls": dict(self.calls),
            "rejected_calls": dict(self.rejected),
            "estimated_usd": {
                role: {
                    "from_reported_tokens": str(self.reported[role]),
                    "reserved_for_unknown_usage": str(self.assumed[role]),
                }
                for role in ROLES
            },
            "estimated_usd_total": str(self.committed),
        }


class MeteredProvider:
    """Wraps a provider so that every call is limited, logged and charged.

    ``record`` receives a ``call_started`` event *before* the call and a
    ``call_finished`` event after it. A started call with no finish event is
    therefore known to be uncertain, even if the process was killed. The status
    is ``ok``, ``rejected`` (:data:`REFUSED`), ``error`` or ``interrupted``.
    """

    def __init__(
        self,
        inner: LLMProvider,
        *,
        role: str,
        price: ModelPrice,
        ledger: Ledger,
        record: Callable[[dict[str, Any]], None],
    ) -> None:
        if role not in ROLES:
            raise ValueError("unknown role")
        self._inner = inner
        self._role = role
        self._price = price
        self._ledger = ledger
        self._record = record
        self._lock = threading.Lock()
        self.item = ""
        """The question the next call belongs to; set by the runner."""
        self.last_usage: TokenUsage | None = None
        self.called = False

    def begin(self, item: str) -> None:
        self.item, self.last_usage, self.called = item, None, False

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        with self._lock:
            reservation = worst_case(request, self._price)
            self._ledger.check(self._role, reservation)
            call = {"item": self.item, "role": self._role}
            self._record(
                {"type": "call_started", **call, "reserved_usd": str(reservation)}
            )
            self.called = True
            usage: TokenUsage | None = None
            status, basis = "interrupted", "reserved"
            failure: str | None = None
            try:
                response = self._inner.generate(request)
                status, usage = "ok", response.usage
                return response
            except Exception as error:
                failure = type(error).__name__
                status = "rejected" if refusal(error) else "error"
                if isinstance(error, RELEASED):
                    basis = "released"
                raise
            finally:
                self.last_usage = usage
                cost = Decimal(0) if basis == "released" else None
                if usage is not None:
                    cost, basis = self._price.cost(usage), "reported"
                self._ledger.record(
                    self._role,
                    cost=cost,
                    reservation=reservation,
                    rejected=status == "rejected",
                )
                self._record(
                    {
                        "type": "call_finished",
                        **call,
                        "status": status,
                        "error": failure,
                        "usage": usage_dict(usage),
                        "charged_usd": str(reservation if cost is None else cost),
                        "basis": basis,
                    }
                )


def usage_dict(usage: TokenUsage | None) -> dict[str, int] | None:
    """Tokens as plain JSON; unknown usage stays ``None``, never zero."""
    return None if usage is None else usage.model_dump()
