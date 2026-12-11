"""Core task complexity estimator and cost-aware multi-model router."""
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple


class RoutingError(ValueError):
    """Raised when no model satisfies hard task constraints or inputs are invalid."""


class ModelTier(str, Enum):
    FAST_OPEN = "fast_open"
    BALANCED = "balanced"
    FRONTIER_REASONING = "frontier_reasoning"


class TaskType(str, Enum):
    PLANNING = "planning"
    ARCHITECTURE = "architecture"
    CODE_EDIT = "code_edit"
    TEST_GENERATION = "test_generation"
    REFACTOR = "refactor"
    BUG_TRIAGE = "bug_triage"
    DOC_FORMAT = "doc_format"


_TASK_TYPE_PRIORS: Dict[TaskType, float] = {
    TaskType.DOC_FORMAT: 0.08,
    TaskType.CODE_EDIT: 0.25,
    TaskType.TEST_GENERATION: 0.35,
    TaskType.REFACTOR: 0.45,
    TaskType.BUG_TRIAGE: 0.58,
    TaskType.PLANNING: 0.72,
    TaskType.ARCHITECTURE: 0.85,
}

_HIGH_COMPLEXITY_CUES: Tuple[Tuple[str, float], ...] = (
    ("distributed", 0.14),
    ("concurrency", 0.14),
    ("deadlock", 0.14),
    ("consensus", 0.15),
    ("architecture", 0.12),
    ("migration", 0.10),
    ("security", 0.11),
    ("invariant", 0.12),
    ("root cause", 0.11),
    ("race condition", 0.14),
    ("trade-off", 0.10),
    ("schema", 0.08),
    ("backward compat", 0.10),
)

_LOW_COMPLEXITY_CUES: Tuple[Tuple[str, float], ...] = (
    ("rename", -0.14),
    ("format", -0.14),
    ("docstring", -0.12),
    ("typo", -0.16),
    ("boilerplate", -0.12),
    ("lint", -0.12),
    ("import sort", -0.14),
    ("comment", -0.10),
)


@dataclass(frozen=True)
class ModelProfile:
    """Cost, latency, and capability profile for a candidate LLM endpoint."""

    model_id: str
    tier: ModelTier
    input_cost_per_1m: float
    output_cost_per_1m: float
    max_context_tokens: int
    avg_latency_ms: int
    capability_score: float
    supports_tools: bool = True
    supports_json_schema: bool = True


@dataclass
class TaskSignal:
    """Observed features of a coding-agent step awaiting model assignment."""

    task_id: str
    prompt: str
    task_type: TaskType = TaskType.CODE_EDIT
    context_tokens: int = 2000
    expected_output_tokens: int = 600
    files_touched: int = 1
    cross_module_deps: int = 0
    requires_tools: bool = False
    requires_json_schema: bool = False
    retry_count: int = 0
    max_latency_ms: Optional[int] = None
    min_capability: Optional[float] = None


@dataclass
class ComplexityBreakdown:
    """Transparent decomposition of estimated task complexity."""

    total_score: float
    task_prior: float
    lexical_adjustment: float
    scope_score: float
    dependency_score: float
    context_pressure: float
    retry_escalation: float
    matched_cues: List[str] = field(default_factory=list)


@dataclass
class RouterPolicy:
    """Policy thresholds governing tier mapping and cost-vs-quality trade-offs."""

    balanced_threshold: float = 0.38
    frontier_threshold: float = 0.68
    escalate_after_retries: int = 1
    budget_pressure: bool = False
    prefer_lowest_cost_in_tier: bool = True


@dataclass
class RouteDecision:
    """Routing decision with cost attribution and fallback chain."""

    task_id: str
    selected_model: str
    tier: ModelTier
    complexity: ComplexityBreakdown
    estimated_cost_usd: float
    baseline_frontier_cost_usd: float
    savings_usd: float
    escalated: bool
    rationale: str
    fallback_chain: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "selected_model": self.selected_model,
            "tier": self.tier.value,
            "complexity_score": round(self.complexity.total_score, 4),
            "matched_cues": self.complexity.matched_cues,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "baseline_frontier_cost_usd": round(self.baseline_frontier_cost_usd, 6),
            "savings_usd": round(self.savings_usd, 6),
            "escalated": self.escalated,
            "rationale": self.rationale,
            "fallback_chain": self.fallback_chain,
        }


@dataclass
class BatchRoutingReport:
    """Aggregate summary across multiple routed agent steps."""

    decisions: List[RouteDecision]
    total_estimated_cost_usd: float
    total_frontier_baseline_usd: float
    total_savings_usd: float
    savings_pct: float
    tier_counts: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_tasks": len(self.decisions),
            "total_estimated_cost_usd": round(self.total_estimated_cost_usd, 6),
            "total_frontier_baseline_usd": round(self.total_frontier_baseline_usd, 6),
            "total_savings_usd": round(self.total_savings_usd, 6),
            "savings_pct": round(self.savings_pct, 2),
            "tier_counts": self.tier_counts,
            "decisions": [d.to_dict() for d in self.decisions],
        }


class ComplexityEstimator:
    """Estimates normalized task complexity [0.0, 1.0] from prompt and structural cues."""

    def estimate(self, signal: TaskSignal) -> ComplexityBreakdown:
        if signal.context_tokens < 0 or signal.files_touched < 0 or signal.retry_count < 0:
            raise RoutingError("TaskSignal counts cannot be negative")

        prior = _TASK_TYPE_PRIORS.get(signal.task_type, 0.35)
        lowered = signal.prompt.lower()

        lex_adj = 0.0
        matched: List[str] = []
        for phrase, weight in _HIGH_COMPLEXITY_CUES:
            if re.search(r"\b" + re.escape(phrase), lowered):
                lex_adj += weight
                matched.append(f"+{phrase}")
        for phrase, weight in _LOW_COMPLEXITY_CUES:
            if re.search(r"\b" + re.escape(phrase), lowered):
                lex_adj += weight
                matched.append(f"-{phrase}")
        lex_adj = max(-0.25, min(0.30, lex_adj))

        scope_score = min(0.22, 0.06 * math.log1p(max(0, signal.files_touched - 1)))
        dep_score = min(0.20, 0.05 * signal.cross_module_deps)
        ctx_pressure = min(0.15, (signal.context_tokens / 128000.0) * 0.15)
        retry_esc = min(0.30, 0.18 * signal.retry_count)

        raw = prior + lex_adj + scope_score + dep_score + ctx_pressure + retry_esc
        total = max(0.0, min(1.0, raw))

        return ComplexityBreakdown(
            total_score=total,
            task_prior=prior,
            lexical_adjustment=lex_adj,
            scope_score=scope_score,
            dependency_score=dep_score,
            context_pressure=ctx_pressure,
            retry_escalation=retry_esc,
            matched_cues=matched,
        )


def _estimate_call_cost(profile: ModelProfile, input_tokens: int, output_tokens: int) -> float:
    return (
        (input_tokens / 1_000_000.0) * profile.input_cost_per_1m
        + (output_tokens / 1_000_000.0) * profile.output_cost_per_1m
    )


class TaskRouter:
    """Routes agent tasks across fast open-weight, balanced, and frontier reasoning models."""

    def __init__(
        self,
        models: Sequence[ModelProfile],
        policy: Optional[RouterPolicy] = None,
        estimator: Optional[ComplexityEstimator] = None,
    ) -> None:
        if not models:
            raise RoutingError("TaskRouter requires at least one ModelProfile")
        self.models: List[ModelProfile] = list(models)
        self.policy = policy or RouterPolicy()
        self.estimator = estimator or ComplexityEstimator()

    @classmethod
    def with_default_catalog(cls, policy: Optional[RouterPolicy] = None) -> "TaskRouter":
        catalog = [
            ModelProfile("qwen3-coder-30b-fast", ModelTier.FAST_OPEN, 0.15, 0.45, 65536, 320, 0.71, True, True),
            ModelProfile("llama-3.3-70b-open", ModelTier.FAST_OPEN, 0.25, 0.65, 131072, 480, 0.77, True, True),
            ModelProfile("gemini-2.5-flash", ModelTier.BALANCED, 0.30, 2.50, 1000000, 650, 0.86, True, True),
            ModelProfile("claude-sonnet-4.5", ModelTier.BALANCED, 3.00, 15.00, 200000, 1100, 0.92, True, True),
            ModelProfile("gemini-2.5-pro", ModelTier.FRONTIER_REASONING, 1.25, 10.00, 1000000, 1650, 0.96, True, True),
            ModelProfile("o3-frontier-reasoner", ModelTier.FRONTIER_REASONING, 10.00, 40.00, 200000, 3200, 0.98, True, True),
        ]
        return cls(catalog, policy=policy)

    def _eligible_models(self, signal: TaskSignal) -> List[ModelProfile]:
        eligible: List[ModelProfile] = []
        total_needed_ctx = signal.context_tokens + signal.expected_output_tokens
        for m in self.models:
            if m.max_context_tokens < total_needed_ctx:
                continue
            if signal.requires_tools and not m.supports_tools:
                continue
            if signal.requires_json_schema and not m.supports_json_schema:
                continue
            if signal.max_latency_ms is not None and m.avg_latency_ms > signal.max_latency_ms:
                continue
            if signal.min_capability is not None and m.capability_score < signal.min_capability:
                continue
            eligible.append(m)
        return eligible

    def _target_tier(
        self, total_score: float, base_score: float, retry_count: int
    ) -> Tuple[ModelTier, bool]:
        bal = self.policy.balanced_threshold + (0.06 if self.policy.budget_pressure else 0.0)
        front = self.policy.frontier_threshold + (0.06 if self.policy.budget_pressure else 0.0)

        def score_to_tier(val: float) -> ModelTier:
            if val >= front:
                return ModelTier.FRONTIER_REASONING
            if val >= bal:
                return ModelTier.BALANCED
            return ModelTier.FAST_OPEN

        base_tier = score_to_tier(base_score)
        tier = score_to_tier(total_score)

        if retry_count >= self.policy.escalate_after_retries:
            if tier == ModelTier.FAST_OPEN:
                tier = ModelTier.BALANCED
            elif (
                tier == ModelTier.BALANCED
                and retry_count >= self.policy.escalate_after_retries + 1
            ):
                tier = ModelTier.FRONTIER_REASONING

        tier_rank = {
            ModelTier.FAST_OPEN: 0,
            ModelTier.BALANCED: 1,
            ModelTier.FRONTIER_REASONING: 2,
        }
        escalated = (retry_count >= self.policy.escalate_after_retries) and (
            tier_rank[tier] > tier_rank[base_tier]
        )
        return tier, escalated

    def route(self, signal: TaskSignal) -> RouteDecision:
        complexity = self.estimator.estimate(signal)
        eligible = self._eligible_models(signal)
        if not eligible:
            raise RoutingError(f"No eligible model satisfies constraints for task '{signal.task_id}'")

        base_score = max(0.0, complexity.total_score - complexity.retry_escalation)
        target_tier, escalated = self._target_tier(
            complexity.total_score, base_score, signal.retry_count
        )
        tier_order = {
            ModelTier.FAST_OPEN: [ModelTier.FAST_OPEN, ModelTier.BALANCED, ModelTier.FRONTIER_REASONING],
            ModelTier.BALANCED: [ModelTier.BALANCED, ModelTier.FRONTIER_REASONING, ModelTier.FAST_OPEN],
            ModelTier.FRONTIER_REASONING: [ModelTier.FRONTIER_REASONING, ModelTier.BALANCED, ModelTier.FAST_OPEN],
        }[target_tier]

        chosen: Optional[ModelProfile] = None
        for tier in tier_order:
            candidates = [m for m in eligible if m.tier == tier]
            if not candidates:
                continue
            if self.policy.prefer_lowest_cost_in_tier:
                candidates.sort(
                    key=lambda m: (
                        _estimate_call_cost(m, signal.context_tokens, signal.expected_output_tokens),
                        -m.capability_score,
                    )
                )
            else:
                candidates.sort(
                    key=lambda m: (
                        -m.capability_score,
                        _estimate_call_cost(m, signal.context_tokens, signal.expected_output_tokens),
                    )
                )
            chosen = candidates[0]
            break

        assert chosen is not None
        est_cost = _estimate_call_cost(chosen, signal.context_tokens, signal.expected_output_tokens)

        frontier_candidates = [
            m for m in eligible if m.tier == ModelTier.FRONTIER_REASONING
        ] or eligible
        frontier_ref = max(frontier_candidates, key=lambda m: m.capability_score)
        baseline_cost = _estimate_call_cost(
            frontier_ref, signal.context_tokens, signal.expected_output_tokens
        )
        savings = max(0.0, baseline_cost - est_cost)

        fallback_chain = [
            m.model_id
            for m in sorted(
                [x for x in eligible if x.model_id != chosen.model_id],
                key=lambda m: (-m.capability_score, m.avg_latency_ms),
            )[:2]
        ]

        rationale = (
            f"complexity={complexity.total_score:.2f} -> target={target_tier.value}, "
            f"selected={chosen.model_id} ({chosen.tier.value})"
        )
        if escalated:
            rationale += f" [escalated after {signal.retry_count} retry]"

        return RouteDecision(
            task_id=signal.task_id,
            selected_model=chosen.model_id,
            tier=chosen.tier,
            complexity=complexity,
            estimated_cost_usd=est_cost,
            baseline_frontier_cost_usd=baseline_cost,
            savings_usd=savings,
            escalated=escalated,
            rationale=rationale,
            fallback_chain=fallback_chain,
        )

    def route_batch(self, signals: Sequence[TaskSignal]) -> BatchRoutingReport:
        decisions = [self.route(s) for s in signals]
        total_est = sum(d.estimated_cost_usd for d in decisions)
        total_base = sum(d.baseline_frontier_cost_usd for d in decisions)
        total_sav = sum(d.savings_usd for d in decisions)
        pct = (total_sav / total_base * 100.0) if total_base > 0 else 0.0
        counts: Dict[str, int] = {t.value: 0 for t in ModelTier}
        for d in decisions:
            counts[d.tier.value] += 1
        return BatchRoutingReport(
            decisions=decisions,
            total_estimated_cost_usd=total_est,
            total_frontier_baseline_usd=total_base,
            total_savings_usd=total_sav,
            savings_pct=pct,
            tier_counts=counts,
        )
