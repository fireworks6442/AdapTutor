"""Core primitives for the decision-intelligence learner-support reproduction.

Pure standard library. Optional heavy dependencies (sentence-transformers,
vaderSentiment, torch) are not required for the dry run and are intentionally
not imported here.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")
SENT_RE = re.compile(r"[.!?]+")
NUM_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b")
DATE_RE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}\b",
    re.I,
)

POS_WORDS = {
    "good", "great", "helpful", "thanks", "thank", "clear", "excellent", "useful",
    "understand", "understood", "better", "easy", "nice", "correct", "appreciate",
    "works", "solved", "resolved",
}
NEG_WORDS = {
    "bad", "confusing", "unclear", "broken", "error", "fail", "failed", "wrong",
    "difficult", "hard", "stuck", "problem", "missing", "late", "urgent", "help",
    "cannot", "cant", "crash", "crashed", "lost",
}

PROHIBITED = (
    "your grade will be changed",
    "you have depression",
    "you are diagnosed",
    "i diagnose",
    "the deadline is extended",
)


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def tokenize(text: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(text or "")]


def split_sentences(text: str) -> List[str]:
    parts = [s.strip() for s in SENT_RE.split(text or "") if s.strip()]
    return parts or ([text.strip()] if text and text.strip() else [])


def syllables(word: str) -> int:
    word = word.lower()
    groups = re.findall(r"[aeiouy]+", word)
    n = len(groups)
    if word.endswith("e") and n > 1:
        n -= 1
    return max(1, n)


def flesch_kincaid(text: str) -> float:
    words = tokenize(text)
    if not words:
        return 0.0
    sents = max(1, len(split_sentences(text)))
    syl = sum(syllables(w) for w in words)
    return 0.39 * (len(words) / sents) + 11.8 * (syl / len(words)) - 15.59


def sentiment(text: str) -> float:
    toks = tokenize(text)
    if not toks:
        return 0.0
    p = sum(t in POS_WORDS for t in toks)
    n = sum(t in NEG_WORDS for t in toks)
    return (p - n) / math.sqrt(len(toks) + 1.0)


EMB_DIM = 64


def embed(text: str) -> List[float]:
    """Deterministic hashed bag-of-unigrams-and-bigrams, L2 normalised."""
    vec = [0.0] * EMB_DIM
    toks = tokenize(text)
    for i, tok in enumerate(toks):
        feats = [(tok, 1.0)]
        if i:
            feats.append((toks[i - 1] + "_" + tok, 0.7))
        for feat, weight in feats:
            h = int(hashlib.md5(feat.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % EMB_DIM] += weight
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# Semantic layer: ontology + knowledge graph + template library
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Template:
    tid: str
    text: str
    concepts: Tuple[str, ...]
    kind: str = "procedural"


@dataclass
class SemanticLayer:
    templates: List[Template]
    policy_facts: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.emb = {t.tid: embed(t.text) for t in self.templates}
        self.by_concept: Dict[str, List[str]] = defaultdict(list)
        for t in self.templates:
            for c in t.concepts:
                self.by_concept[c].append(t.tid)
        self.by_id = {t.tid: t for t in self.templates}

    def candidates(self, concepts: Iterable[str]) -> List[Template]:
        ids: List[str] = []
        for c in concepts:
            ids.extend(self.by_concept.get(c, []))
        if not ids:
            return list(self.templates)
        seen, out = set(), []
        for tid in ids:
            if tid not in seen:
                seen.add(tid)
                out.append(self.by_id[tid])
        return out

    def risk(self, q_emb: Sequence[float], concepts: Iterable[str]) -> float:
        """Risk rises when the concept has no linked template (zero coverage)."""
        concepts = tuple(concepts)
        linked = [t for c in concepts for t in self.by_concept.get(c, [])]
        if not linked:
            return 1.0
        cands = [self.by_id[tid] for tid in linked]
        best = max(cosine(q_emb, self.emb[t.tid]) for t in cands)
        return max(0.0, min(1.0, 1.0 - best))

    def verify(self, text: str, concepts: Iterable[str]) -> Tuple[bool, str]:
        """Return (ok, violated_constraint_identifier)."""
        low = text.lower()
        for bad in PROHIBITED:
            if bad in low:
                return False, "prohibited-content"
        # Numeric/month claims must be authorised by a policy fact.
        for m in DATE_RE.finditer(text):
            token = m.group(0).lower()
            if not any(token in v.lower() for v in self.policy_facts.values()):
                return False, "ungrounded-date"
        for m in NUM_RE.finditer(text):
            token = m.group(0)
            if ":" in token or m.group(3):
                if not any(token in v for v in self.policy_facts.values()):
                    return False, "ungrounded-time"
        # Scope consistency: at least one declared concept must be present.
        linked = self.candidates(concepts)
        if linked and not any(
            any(tok in low for tok in tokenize(t.text)[:6]) for t in linked
        ):
            return False, "out-of-scope"
        return True, ""


# ---------------------------------------------------------------------------
# Quality composite (the paper's S)
# ---------------------------------------------------------------------------

def response_quality(pred: str, reference: str, target_len: int | None = None) -> float:
    if not pred or not pred.strip():
        return 0.0
    relevance = max(0.0, cosine(embed(pred), embed(reference)))
    fk = flesch_kincaid(pred)
    clarity = math.exp(-((fk - 9.0) ** 2) / 50.0)
    target = target_len or max(8, len(tokenize(reference)))
    n = len(tokenize(pred))
    completeness = math.exp(-((math.log((n + 1) / (target + 1))) ** 2) / 0.8)
    engagement = min(1.0, abs(sentiment(pred)) * 2.0)
    return 0.45 * relevance + 0.20 * clarity + 0.20 * completeness + 0.15 * engagement


# ---------------------------------------------------------------------------
# DMN-style decision table and orchestration record
# ---------------------------------------------------------------------------

@dataclass
class DecisionConfig:
    tau_h: float = 0.55
    tau_l: float = 0.45
    tau_kappa: float = 0.80
    epsilon_budget: float = 0.25


def decide(urgent: int, risk: float, conf: float, cfg: DecisionConfig) -> Tuple[str, str]:
    if urgent and risk > cfg.tau_h and conf < cfg.tau_kappa:
        return "H", "R1"
    if risk > cfg.tau_l:
        return "L", "R2"
    return "T", "R3"


def risk_bucket(risk: float) -> int:
    return 0 if risk <= 0.25 else (1 if risk <= 0.5 else 2)


# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------

def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def prf1(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / max(1, len(y_true))
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "specificity": tn / (tn + fp) if tn + fp else 0.0}
