"""Request-local limits and duplicate suppression. No retrieval or model calls."""
from dataclasses import dataclass
import math
import re
import unicodedata


@dataclass(frozen=True)
class Limits:
    max_steps: int = 6
    max_searches: int = 3
    max_visuals: int = 4
    max_children: int = 16
    max_stalls: int = 2
    max_invalid: int = 2
    search_limit: int = 3


# Heuristics for near duplicates only. Never interpret cosine as evidence quality.
_SIMILARITY = 0.97
_OVERLAP = 0.6


def _tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return tuple(re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)*%?|\d+(?:\.\d+)*%?|[^\W\d_]+", text))


def _unit(vector):
    if vector is None:
        return ()
    try:
        values = tuple(float(x) for x in vector)
        norm = math.hypot(*values)
    except (TypeError, ValueError, OverflowError):
        return ()
    return tuple(x/norm for x in values) if norm and math.isfinite(norm) else ()


@dataclass
class _Search:
    scope: tuple
    tokens: tuple
    gap: tuple
    vector: tuple
    stalled: bool = False

    def duplicate(self, other):
        if self.scope != other.scope:
            return None
        if self.tokens == other.tokens:
            return "duplicate_search"
        if not self.gap or self.gap != other.gap or not self.vector or len(self.vector) != len(other.vector):
            return None
        numbers = lambda terms: [s for s in terms if re.search(r"\d", s)]
        if numbers(self.tokens) != numbers(other.tokens):
            return None
        a, b = set(self.tokens), set(other.tokens)
        if not self.stalled and len(a & b) < _OVERLAP * len(a | b):
            return None
        cosine = sum(x*y for x,y in zip(self.vector, other.vector))
        return "similar_search" if cosine >= _SIMILARITY else None


class Guard:
    """Check before dispatch. Record an executed step and observe its gain once.

    The caller may still accept a valid finish after reaching the final step.
    Per-tool limits only block that tool. The evidence pool enforces max_children.
    """
    def __init__(self, limits=Limits()):
        self.limits = limits
        self.steps = self.searches = self.visuals = self.stalls = self.invalid = 0
        self._seen = set()
        self._history = []
        self._pending = None

    def terminal(self):
        if self.invalid >= self.limits.max_invalid or self.stalls >= self.limits.max_stalls:
            return "exhausted"
        if self.steps >= self.limits.max_steps:
            return "budget_exceeded"
        return None

    def check(self, action, keys, *, query="", gap="", vector=None) -> str | None:
        stop = self.terminal()
        if stop:
            return stop
        if action == "search_evidence":
            if self.searches >= self.limits.max_searches:
                return "search_budget"
            new = _Search(tuple(keys), _tokens(query), _tokens(gap), _unit(vector))
            if not new.tokens:
                return "invalid_query"
            for old in self._history:
                reason = old.duplicate(new)
                if reason:
                    return reason
            return None
        if action not in ("read_candidates", "read_parent", "read_visual"):
            return "invalid_action"
        if action == "read_visual" and self.visuals >= self.limits.max_visuals:
            return "visual_budget"
        if not keys or not all(keys) or len(set(keys)) != len(keys):
            return "invalid_target"
        if any((action, k) in self._seen for k in keys):
            return "duplicate_target"
        return None

    def record(self, action, keys, *, query="", gap="", vector=None):
        self.steps += 1
        self.invalid = 0
        self._pending = None
        if action == "search_evidence":
            self.searches += 1
            self._pending = _Search(tuple(keys), _tokens(query), _tokens(gap), _unit(vector))
            self._history.append(self._pending)
        else:
            self.visuals += int(action == "read_visual")
            self._seen.update((action,k) for k in keys)

    def observe(self, progress: bool):
        self.stalls = 0 if progress else self.stalls + 1
        if self._pending is not None:
            self._pending.stalled = not progress
            self._pending = None

    def reject(self):
        self.invalid += 1
