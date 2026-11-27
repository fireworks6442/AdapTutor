"""ACT-MOOC experiment: risk triage and intervention routing.

The dataset (act-mooc.csv.gz) contains 411,749 learner actions with four
anonymised behavioural features, a relative timestamp, a course-target id, a
user id, and a binary risk label (~1% positives). There is no text, so the
semantic layer here holds an intervention ontology rather than course prose,
and response quality is scored with an explicit rubric instead of a human
reference reply. This is stated in the paper.
"""

from __future__ import annotations

import csv
import gzip
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from core import flesch_kincaid, sentiment, tokenize


@dataclass
class ActRecord:
    rid: str
    user: int
    target: int
    ts: float
    feats: List[float]
    label: int
    band: str = "low"


# ---------------------------------------------------------------------------
# Data loading and causal feature engineering
# ---------------------------------------------------------------------------

def load_actions(path: str, max_users: Optional[int] = None,
                 seed: int = 13) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[ActRecord]]:
    rows = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            rows.append((int(r["USERID"]), float(r["TIMESTAMP"]), int(r["TARGETID"]),
                         float(r["FEATURE0"]), float(r["FEATURE1"]),
                         float(r["FEATURE2"]), float(r["FEATURE3"]),
                         int(r["LABEL"])))
    users = sorted({r[0] for r in rows})
    if max_users and max_users < len(users):
        rng = random.Random(seed)
        users = sorted(rng.sample(users, max_users))
        keep = set(users)
        rows = [r for r in rows if r[0] in keep]
    rows.sort(key=lambda r: (r[0], r[1]))

    X, y, uid, recs = [], [], [], []
    cur_user = None
    idx = 0
    first_ts = 0.0
    prev_ts = 0.0
    seen_targets: set = set()
    running = np.zeros(4)
    for (u, ts, target, f0, f1, f2, f3, label) in rows:
        if u != cur_user:
            cur_user = u
            idx = 0
            first_ts = ts
            prev_ts = ts
            seen_targets = set()
            running = np.zeros(4)
        dt = ts - prev_ts
        elapsed = ts - first_ts
        n_targets = len(seen_targets)
        days = elapsed / 86400.0
        rate = idx / (days + 1.0)
        feat = [f0, f1, f2, f3,
                math.log1p(max(0.0, dt)),
                math.log1p(max(0.0, elapsed)),
                idx / 50.0,
                n_targets / 10.0,
                rate,
                running[0], running[1], running[2], running[3]]
        X.append(feat)
        y.append(label)
        uid.append(u)
        recs.append(ActRecord(rid=f"a{len(recs)}", user=u, target=target, ts=ts,
                              feats=feat, label=label))
        seen_targets.add(target)
        running = running * 0.9 + 0.1 * np.array([f0, f1, f2, f3])
        prev_ts = ts
        idx += 1
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int), np.asarray(uid), recs


def group_split(uid: np.ndarray, seed: int = 13, train=0.70, val=0.15):
    users = sorted(set(uid.tolist()))
    rng = random.Random(seed)
    rng.shuffle(users)
    n = len(users)
    tr_u = set(users[: int(train * n)])
    va_u = set(users[int(train * n): int((train + val) * n)])
    te_u = set(users[int((train + val) * n):])
    tr = np.array([u in tr_u for u in uid])
    va = np.array([u in va_u for u in uid])
    te = np.array([u in te_u for u in uid])
    return tr, va, te


# ---------------------------------------------------------------------------
# Risk assessor
# ---------------------------------------------------------------------------

class RiskModel:
    def __init__(self, seed: int = 13):
        self.clf = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=0.1,
            class_weight="balanced", random_state=seed,
        )
        self.threshold = 0.5

    def fit(self, X, y):
        self.clf.fit(X, y)
        return self

    def proba(self, X):
        return self.clf.predict_proba(X)[:, 1]

    def tune(self, X, y):
        p = self.proba(X)
        best_t, best_f1 = 0.5, -1.0
        for t in np.linspace(0.05, 0.95, 37):
            pred = (p >= t).astype(int)
            tp = int(((pred == 1) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            fn = int(((pred == 0) & (y == 1)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            if f1 > best_f1:
                best_t, best_f1 = float(t), f1
        self.threshold = best_t
        return best_t

    def evaluate(self, X, y):
        p = self.proba(X)
        pred = (p >= self.threshold).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        return {
            "accuracy": float((tp + tn) / max(1, len(y))),
            "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "auc": float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else 0.0,
            "pr_auc": float(average_precision_score(y, p)) if len(set(y.tolist())) > 1 else 0.0,
            "p_at_1": float(y[np.argsort(-p)[:max(1, int(0.01 * len(y)))]].mean()),
            "p_at_5": float(y[np.argsort(-p)[:max(1, int(0.05 * len(y)))]].mean()),
            "threshold": self.threshold,
        }


# ---------------------------------------------------------------------------
# Intervention ontology, templates, rubric
# ---------------------------------------------------------------------------

BANDS = ("low", "medium", "high")

# Three intervention strategies per risk band. The strategies are deliberately
# heterogeneous (short nudge / concrete plan / empathic outreach) so that the
# best intervention depends on the learner's recent pace; this is what makes a
# state-dependent policy different from any fixed template.
TEMPLATES: Dict[str, List[str]] = {
    "low": [
        "On track. Continue to the next module and keep your pace.",
        "Your progress is steady. Plan the next two modules this week and keep your pace.",
        "We appreciate your effort and want to support your progress. Keep going, and reach out if anything feels hard.",
    ],
    "medium": [
        "Your pace slowed. Rejoin the next module today.",
        "Your activity slowed this week. Plan two short sessions and check the upcoming deadline.",
        "We understand that life gets busy. You are not alone: contact student support and we will help you plan a realistic week.",
    ],
    "high": [
        "We are concerned about you. Contact student support today.",
        "Your progress has stalled. Contact your advisor this week and plan two short sessions.",
        "We understand this is a difficult time. You matter to us, so please reach out to your advisor or student support and let us help.",
    ],
}

BAND_KEYWORDS = {
    "low": ("continue", "keep", "next", "progress"),
    "medium": ("plan", "schedule", "deadline", "week"),
    "high": ("advisor", "support", "contact", "help"),
}
EMPATHY_WORDS = ("you", "your", "support", "help", "concern", "understand")


def state_text(rec: ActRecord) -> str:
    f = rec.feats
    return (f"action index {int(f[6] * 50)}, inactivity {math.expm1(f[4]):.0f} seconds, "
            f"distinct targets {int(f[7] * 10)}, pace {f[8]:.2f}, "
            f"engagement indices {f[0]:.2f}/{f[1]:.2f}/{f[2]:.2f}/{f[3]:.2f}")


def intervention_quality(text: str, band: str, activity: int = 1) -> float:
    """Transparent rubric: no human reference reply exists for this dataset.

    ``activity`` is the learner's recent pace bucket (0 slow, 1 medium, 2 fast).
    It makes the best intervention state-dependent, so a learned policy can
    improve on a single static template.
    """
    low = (text or "").lower()
    toks = tokenize(text)
    if not toks:
        return 0.0
    kw = BAND_KEYWORDS[band]
    relevance = sum(1 for k in kw if k in low) / len(kw)
    fk = flesch_kincaid(text)
    clarity = math.exp(-((fk - 9.0) ** 2) / 50.0)
    target = 30
    length = math.exp(-((math.log((len(toks) + 1) / (target + 1))) ** 2) / 0.8)
    empathy = min(1.0, sum(w in low for w in EMPATHY_WORDS) / 2.0)
    if activity >= 2:      # fast learners: keep it short
        fit = 1.0 if len(toks) <= 14 else 0.0
    elif activity == 1:    # steady learners: a concrete plan
        fit = 1.0 if ("plan" in low or "schedule" in low) else 0.0
    else:                  # stalled learners: empathy first
        fit = 1.0 if empathy >= 0.5 else 0.0
    return 0.30 * relevance + 0.15 * clarity + 0.15 * length + 0.20 * empathy + 0.20 * fit


def band_of(p: float, tau_l: float, tau_h: float) -> str:
    if p >= tau_h:
        return "high"
    if p >= tau_l:
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# Template agent (Q-learning) over band-scoped interventions
# ---------------------------------------------------------------------------

# Instructor-authored strategy ordering used as the imitation prior: reassure
# and nudge low risk, propose a concrete plan for medium risk, and route to a
# human support channel for high risk. It is fixed per band and is deliberately
# independent of the pace bucket that the learner state adds, so RL still has
# something to refine.
GUIDELINE = {"low": 0, "medium": 1, "high": 2}


class TemplatePolicy:
    def __init__(self, seed: int = 13, lr: float = 0.2):
        self.q: Dict[Tuple[str, str], float] = {}
        self.rng = random.Random(seed)
        self.lr = lr

    @staticmethod
    def _state(band: str, rec: ActRecord) -> str:
        activity = int(min(2, rec.feats[8]))
        return f"{band}|{activity}"

    def fit(self, recs: Sequence[ActRecord], probs: Sequence[float],
            tau_l: float, tau_h: float, epochs: int = 12,
            seed: int = 13, learn: bool = True, use_il: bool = True):
        rng = random.Random(seed)
        history = []
        if learn and use_il:
            # Behavioural-cloning warm start: the guideline strategy is scored
            # once per state so the Q-table starts from instructor practice
            # instead of from zero.
            for rec, p in zip(recs, probs):
                band = band_of(p, tau_l, tau_h)
                s = self._state(band, rec)
                a = TEMPLATES[band][GUIDELINE[band]]
                r = intervention_quality(a, band, int(min(2, rec.feats[8])))
                self.q[(s, a)] = 0.5 * r
        for ep in range(epochs):
            eps = max(0.05, 0.5 * (1 - ep / max(1, epochs)))
            scores = []
            for rec, p in zip(recs, probs):
                band = band_of(p, tau_l, tau_h)
                s = self._state(band, rec)
                actions = TEMPLATES[band]
                if learn and rng.random() > eps:
                    a = max(actions, key=lambda t: self.q.get((s, t), 0.0))
                else:
                    a = rng.choice(actions) if learn else actions[0]
                r = intervention_quality(a, band, int(min(2, rec.feats[8])))
                scores.append(r)
                if learn:
                    cur = self.q.get((s, a), 0.0)
                    self.q[(s, a)] = cur + self.lr * (r - cur)
            history.append(float(np.mean(scores)))
        return history

    def respond(self, rec: ActRecord, p: float, tau_l: float, tau_h: float) -> Tuple[str, str]:
        band = band_of(p, tau_l, tau_h)
        s = self._state(band, rec)
        actions = TEMPLATES[band]
        a = max(actions, key=lambda t: self.q.get((s, t), 0.0))
        return a, band


def evaluate_rule(recs: Sequence[ActRecord], probs: Sequence[float],
                  tau_l: float, tau_h: float, kind: str, seed: int = 13):
    """Non-learned intervention selectors used as baselines."""
    rng = random.Random(seed)
    q = []
    for r, p in zip(recs, probs):
        b = band_of(p, tau_l, tau_h)
        a = int(min(2, r.feats[8]))
        if kind == "guideline":       # band-level prior strategy
            idx = GUIDELINE[b]
        elif kind == "pace":          # pace rule that ignores risk band
            idx = {2: 0, 1: 1, 0: 2}[a]
        else:                          # random strategy within the band
            idx = rng.randrange(len(TEMPLATES[b]))
        q.append(intervention_quality(TEMPLATES[b][idx], b, a))
    return {"mean_quality": float(np.mean(q)), "peak_quality": float(np.max(q))}


def evaluate_templates(policy: TemplatePolicy, recs: Sequence[ActRecord],
                       probs: Sequence[float], tau_l: float, tau_h: float):
    q, bands = [], []
    for r, p in zip(recs, probs):
        b = band_of(p, tau_l, tau_h)
        q.append(intervention_quality(policy.respond(r, p, tau_l, tau_h)[0], b,
                                      int(min(2, r.feats[8]))))
        bands.append(b)
    out = {"mean_quality": float(np.mean(q)), "peak_quality": float(np.max(q))}
    out["by_band"] = {b: round(float(np.mean([x for x, bb in zip(q, bands) if bb == b])), 4)
                      for b in ("low", "medium", "high") if b in bands}
    return out
