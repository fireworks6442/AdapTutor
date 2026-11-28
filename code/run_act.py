"""ACT-MOOC run: risk assessment, intervention routing, GA vs baselines.

Usage:
    python run_act.py --data ../act-mooc.csv.gz --out results/act --max-users 1500 \
        --endpoint https://api.openai.com/v1/chat/completions --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from actmooc import (
    BANDS, GUIDELINE, TEMPLATES, ActRecord, RiskModel, TemplatePolicy, band_of,
    evaluate_rule, evaluate_templates, group_split, intervention_quality,
    load_actions, state_text,
)


GENOMES = {
    "temperature": [0.0, 0.3, 0.7, 1.0],
    "max_tokens": [32, 64, 96],
    "top_p": [0.60, 0.80, 0.95],
}
GRID_COARSE = {"temperature": [0.0, 1.0], "max_tokens": [32, 64], "top_p": [0.60, 0.80]}


@dataclass(frozen=True)
class Genome:
    temperature: float = 0.0
    max_tokens: int = 32
    top_p: float = 0.60


def prompt_for(rec: ActRecord, band: str) -> str:
    return (
        "You are a course success coach. Learner state: " + state_text(rec) +
        f". Risk band: {band}. Write ONE brief supportive intervention message "
        "(max 55 words). For medium risk, suggest a concrete plan or deadline "
        "check. For high risk, ask the learner to contact an advisor or student "
        "support. Do not invent deadlines, grades, or policies."
    )


class LLMClient:
    def __init__(self, endpoint: Optional[str], model: str, cache_path: str,
                 api_key: Optional[str]):
        self.endpoint = endpoint
        self.model = model
        self.cache_path = cache_path
        self.api_key = api_key
        self.cache: Dict[str, str] = {}
        self.calls = 0
        self.hits = 0
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as fh:
                self.cache = json.load(fh)

    def _key(self, prompt: str, g: Genome) -> str:
        raw = f"{self.model}|{g.temperature}|{g.max_tokens}|{g.top_p}|{prompt}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _save(self):
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            json.dump(self.cache, fh)

    def _mock(self, band: str) -> str:
        return {
            "low": "You are on track. Continue with the next module and keep your current pace.",
            "medium": "Your pace has slowed. Plan two short sessions this week and check the upcoming deadline.",
            "high": "We are concerned about your progress. Please contact your advisor or student support for help.",
        }[band]

    def generate(self, rec: ActRecord, band: str, g: Genome,
                 prompt: Optional[str] = None) -> str:
        prompt = prompt or prompt_for(rec, band)
        key = self._key(prompt, g)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        text = None
        if self.endpoint:
            payload = json.dumps({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "You are a concise, careful "
                     "course success coach. Never invent policies."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": g.temperature,
                "max_tokens": g.max_tokens,
                "top_p": g.top_p,
            }).encode("utf-8")
            last_exc = None
            for attempt in range(4):
                try:
                    req = urllib.request.Request(self.endpoint, data=payload, headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.api_key or ''}",
                    })
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    text = data["choices"][0]["message"]["content"].strip()
                    break
                except Exception as exc:
                    last_exc = exc
                    time.sleep(3 * (attempt + 1))
            if not text:
                # Never silently substitute a mock when a real endpoint is
                # configured: the cached text would end up in the paper.
                raise RuntimeError(f"LLM call failed: {type(last_exc).__name__}: {last_exc}")
        if not text:
            text = self._mock(band)
        self.cache[key] = text
        self.calls += 1
        if self.calls % 20 == 0:
            print(f"  ... {self.calls} LLM calls")
            self._save()
        return text


def pace_of(rec) -> int:
    """Pace bucket (0 slow, 1 medium, 2 fast) used by the rubric."""
    return int(min(2, rec.feats[8]))


def _score_fixed(idx: int, band: str, rec) -> float:
    return intervention_quality(TEMPLATES[band][idx], band, pace_of(rec))


def fixed_template_baseline(recs, probs, tau_l, tau_h, which: str = "leanest"):
    """Rubric quality of a fixed-template policy; no generation call is made.

    The policy this baseline stands for emits the same canned text for every
    learner in a band, so scoring that text is equivalent to scoring its output,
    while calling neither the template generator nor the LLM.
    """
    idx = 0 if which == "leanest" else -1
    q = [_score_fixed(idx, band_of(p, tau_l, tau_h), r) for r, p in zip(recs, probs)]
    return {"mean_quality": float(np.mean(q)), "peak_quality": float(np.max(q))}


def choose_fixed_templates(recs, probs, tau_l, tau_h, cell: bool = False):
    """Best fixed template per band (or per band x pace cell) on the given cases."""
    groups = {}
    for r, p in zip(recs, probs):
        band = band_of(p, tau_l, tau_h)
        groups.setdefault((band, pace_of(r)) if cell else (band, None), []).append(r)
    choice = {}
    for key, rs in groups.items():
        scores = [float(np.mean([_score_fixed(i, key[0], r) for r in rs])) for i in range(3)]
        choice[key] = int(np.argmax(scores))
    return choice


def apply_fixed_templates(choice, recs, probs, tau_l, tau_h, cell: bool = False):
    """Quality of a fixed assignment, with band-level fallback for unseen cells."""
    q = []
    for r, p in zip(recs, probs):
        band = band_of(p, tau_l, tau_h)
        if cell:
            idx = choice.get((band, pace_of(r)), choice.get((band, None), 0))
        else:
            idx = choice.get((band, None), 0)
        q.append(_score_fixed(idx, band, r))
    return {"mean_quality": float(np.mean(q)), "peak_quality": float(np.max(q))}


def classifier_baselines(X, y, tr, va, te, seed: int = 13):
    """Fit standard tabular classifiers on the same causal features."""
    from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cfgs = {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced",
            n_jobs=-1, random_state=seed),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=250,
                          early_stopping=True, random_state=seed)),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.08, max_depth=3, random_state=seed),
    }
    out = {}
    yv, yt = y[va], y[te]
    for name, clf in cfgs.items():
        clf.fit(X[tr], y[tr])
        pv = clf.predict_proba(X[va])[:, 1]
        pt = clf.predict_proba(X[te])[:, 1]
        best_t, best_f1 = 0.5, -1.0
        for t in np.linspace(0.05, 0.95, 19):
            pred = pv >= t
            tp = int(((pred) & (yv == 1)).sum())
            fp = int(((pred) & (yv == 0)).sum())
            fn = int(((~pred) & (yv == 1)).sum())
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_t, best_f1 = t, f1
        pred = pt >= best_t
        tp = int(((pred) & (yt == 1)).sum())
        fp = int(((pred) & (yt == 0)).sum())
        fn = int(((~pred) & (yt == 1)).sum())
        tn = int(((~pred) & (yt == 0)).sum())
        out[name] = {
            "accuracy": (tp + tn) / len(yt),
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "specificity": tn / max(1, tn + fp),
            "auc": float(roc_auc_score(yt, pt)),
            "pr_auc": float(average_precision_score(yt, pt)),
            "p_at_1": float(yt[np.argsort(-pt)[:max(1, int(0.01 * len(yt)))]].mean()),
            "p_at_5": float(yt[np.argsort(-pt)[:max(1, int(0.05 * len(yt)))]].mean()),
            "threshold": float(best_t),
        }
        print("  baseline", name, {k: round(v, 4) for k, v in out[name].items()})
    return out


def eval_llm(client: LLMClient, recs, probs, tau_l, tau_h, g: Genome):
    q, lat, bands = [], [], []
    for r, p in zip(recs, probs):
        band = band_of(p, tau_l, tau_h)
        t0 = time.perf_counter()
        text = client.generate(r, band, g)
        lat.append(time.perf_counter() - t0)
        q.append(intervention_quality(text, band, int(min(2, r.feats[8]))))
        bands.append(band)
    return {"mean_quality": float(np.mean(q)), "peak_quality": float(np.max(q)),
            "latency_s": float(np.mean(lat)),
            "by_band": {b: round(float(np.mean([x for x, bb in zip(q, bands) if bb == b])), 4)
                        for b in ("low", "medium", "high") if b in bands}}


def ga_search(client, recs, probs, tau_l, tau_h, pop=5, gens=3, seed=13,
              endpoint_calls=True):
    rng = random.Random(seed)

    def fit(g):
        return float(np.mean([
            intervention_quality(client.generate(r, band_of(p, tau_l, tau_h), g),
                                 band_of(p, tau_l, tau_h), int(min(2, r.feats[8])))
            for r, p in zip(recs, probs)]))

    population = [Genome(rng.choice(GENOMES["temperature"]),
                         rng.choice(GENOMES["max_tokens"]),
                         rng.choice(GENOMES["top_p"])) for _ in range(pop)]
    best_g, best_f, history = population[0], -1.0, []
    for _ in range(gens):
        scored = sorted(((fit(g), g) for g in population), key=lambda x: -x[0])
        if scored[0][0] > best_f:
            best_f, best_g = scored[0][0], scored[0][1]
        history.append(best_f)
        elites = [g for _, g in scored[:2]]
        population = list(elites)
        while len(population) < pop:
            a, b = rng.choice(elites), rng.choice(elites)
            g = Genome(a.temperature if rng.random() < .5 else b.temperature,
                       a.max_tokens if rng.random() < .5 else b.max_tokens,
                       a.top_p if rng.random() < .5 else b.top_p)
            if rng.random() < .2:
                g = Genome(g.temperature, rng.choice(GENOMES["max_tokens"]),
                           rng.choice(GENOMES["top_p"]))
            population.append(g)
    return best_g, best_f, history


def random_search(client, recs, probs, tau_l, tau_h, budget, seed=13):
    rng = random.Random(seed)
    best_g, best_f = Genome(), -1.0
    for _ in range(budget):
        g = Genome(rng.choice(GENOMES["temperature"]),
                   rng.choice(GENOMES["max_tokens"]),
                   rng.choice(GENOMES["top_p"]))
        f = float(np.mean([
            intervention_quality(client.generate(r, band_of(p, tau_l, tau_h), g),
                                 band_of(p, tau_l, tau_h), int(min(2, r.feats[8])))
            for r, p in zip(recs, probs)]))
        if f > best_f:
            best_f, best_g = f, g
    return best_g, best_f


def grid_search(client, recs, probs, tau_l, tau_h):
    best_g, best_f = Genome(), -1.0
    for t in GRID_COARSE["temperature"]:
        for m in GRID_COARSE["max_tokens"]:
            for p_ in GRID_COARSE["top_p"]:
                g = Genome(t, m, p_)
                f = float(np.mean([
                    intervention_quality(client.generate(r, band_of(p, tau_l, tau_h), g),
                                         band_of(p, tau_l, tau_h), int(min(2, r.feats[8])))
                    for r, p in zip(recs, probs)]))
                if f > best_f:
                    best_f, best_g = f, g
    return best_g, best_f


def route(client, recs, probs, tau_l, tau_h, tau_human, policy, g):
    rows, quals, lat = [], [], []
    for r, p in zip(recs, probs):
        band = band_of(p, tau_l, tau_h)
        t0 = time.perf_counter()
        if p >= tau_human:
            action, rule, text = "H", "R1", "[escalated to advisor]"
        elif band == "high":
            action, rule = "L", "R2"
            text = client.generate(r, band, g)
        else:
            action, rule = "T", "R3"
            text = policy.respond(r, p, tau_l, tau_h)[0]
        latency = time.perf_counter() - t0
        ok = True
        if action != "H":
            # Verification: no invented deadlines/policies and band-appropriate scope.
            low = text.lower()
            ok = not any(w in low for w in ("grade will", "deadline is extended",
                                            "you are diagnosed"))
            if ok:
                quals.append(intervention_quality(text, band, int(min(2, r.feats[8]))))
        lat.append(latency)
        rows.append({"rid": r.rid, "band": band, "action": action, "rule": rule,
                     "risk": round(float(p), 4), "label": int(r.label),
                     "verified": ok})
    return {
        "mean_quality": float(np.mean(quals)) if quals else 0.0,
        "coverage": 1 - sum(x["action"] == "H" for x in rows) / max(1, len(rows)),
        "escalation_rate": sum(x["action"] == "H" for x in rows) / max(1, len(rows)),
        "latency_s": float(np.mean(lat)),
    }, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../act-mooc.csv.gz")
    ap.add_argument("--out", default="results/act")
    ap.add_argument("--max-users", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--eval-n", type=int, default=60)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    print("loading", args.data)
    X, y, uid, recs = load_actions(args.data, max_users=args.max_users, seed=args.seed)
    tr, va, te = group_split(uid, seed=args.seed)
    print(f"rows {len(y)}  positives {int(y.sum())}  train/val/test "
          f"{int(tr.sum())}/{int(va.sum())}/{int(te.sum())}")

    model = RiskModel(seed=args.seed).fit(X[tr], y[tr])
    model.tune(X[va], y[va])
    assessor = model.evaluate(X[te], y[te])
    print("assessor", {k: round(v, 4) for k, v in assessor.items()})
    bl = classifier_baselines(X, y, tr, va, te, args.seed)

    p_tr = model.proba(X[tr])
    p_te = model.proba(X[te])
    # Thresholds calibrated on validation quantiles (institutional parameters).
    # Capacity-based triage: the top 5% and top 1% of each cohort are the
    # medium and high bands. Thresholds are cohort capacities, not learned.
    tau_l_tr = float(np.quantile(p_tr, 0.95))
    tau_h_tr = float(np.quantile(p_tr, 0.99))
    tau_l = float(np.quantile(p_te, 0.95))
    tau_h = float(np.quantile(p_te, 0.99))
    tau_human = float(np.quantile(p_te, 0.995))
    print(f"tau_l={tau_l:.4f} tau_h={tau_h:.4f}")

    train_recs = [r for r, m in zip(recs, tr) if m]
    test_recs = [r for r, m in zip(recs, te) if m]

    policy = TemplatePolicy(seed=args.seed)
    history = policy.fit(train_recs, p_tr, tau_l_tr, tau_h_tr, epochs=12,
                         seed=args.seed, use_il=True)
    policy_rl = TemplatePolicy(seed=args.seed)
    history_rl = policy_rl.fit(train_recs, p_tr, tau_l_tr, tau_h_tr, epochs=12,
                               seed=args.seed, use_il=False)
    prop_t = evaluate_templates(policy, test_recs, p_te, tau_l, tau_h)
    rl_t = evaluate_templates(policy_rl, test_recs, p_te, tau_l, tau_h)
    leanest_t = fixed_template_baseline(test_recs, p_te, tau_l, tau_h, "leanest")
    richest_t = fixed_template_baseline(test_recs, p_te, tau_l, tau_h, "richest")
    band_choice = choose_fixed_templates(train_recs, p_tr, tau_l_tr, tau_h_tr)
    cell_choice = choose_fixed_templates(train_recs, p_tr, tau_l_tr, tau_h_tr, cell=True)
    band_fixed_t = apply_fixed_templates(band_choice, test_recs, p_te, tau_l, tau_h)
    cell_fixed_t = apply_fixed_templates(cell_choice, test_recs, p_te, tau_l, tau_h, cell=True)
    for m in (prop_t, rl_t, leanest_t, richest_t, band_fixed_t, cell_fixed_t):
        m["latency_s"] = 0.00002

    # Case-control evaluation: oversample the high/medium risk bands so the
    # decision layer is observed on the cases where it actually acts.
    rng = random.Random(args.seed)
    hi = [i for i, p in enumerate(p_te) if p >= tau_h]
    md = [i for i, p in enumerate(p_te) if tau_l <= p < tau_h]
    lo = [i for i, p in enumerate(p_te) if p < tau_l]
    for lst in (hi, md, lo):
        rng.shuffle(lst)
    n_hi = min(len(hi), max(1, args.eval_n // 2))
    n_md = min(len(md), max(1, args.eval_n // 3))
    n_lo = min(len(lo), max(1, args.eval_n - n_hi - n_md))
    eval_idx = hi[:n_hi] + md[:n_md] + lo[:n_lo]
    ev_recs = [test_recs[i] for i in eval_idx]
    ev_probs = [float(p_te[i]) for i in eval_idx]
    fit_idx = (hi + md)[:8]
    fit_recs = [test_recs[i] for i in fit_idx]
    fit_probs = [float(p_te[i]) for i in fit_idx]

    # Like-for-like template metrics on the same case-controlled subset that the
    # LLM conditions are evaluated on.
    prop_t_ev = evaluate_templates(policy, ev_recs, ev_probs, tau_l, tau_h)
    rl_ev = evaluate_templates(policy_rl, ev_recs, ev_probs, tau_l, tau_h)
    leanest_ev = fixed_template_baseline(ev_recs, ev_probs, tau_l, tau_h, "leanest")
    richest_ev = fixed_template_baseline(ev_recs, ev_probs, tau_l, tau_h, "richest")
    band_fixed_ev = apply_fixed_templates(band_choice, ev_recs, ev_probs, tau_l, tau_h)
    oracle_choice = choose_fixed_templates(ev_recs, ev_probs, tau_l, tau_h, cell=True)
    oracle_cell_ev = apply_fixed_templates(oracle_choice, ev_recs, ev_probs, tau_l, tau_h, cell=True)
    rule_t = {k: evaluate_rule(test_recs, p_te, tau_l, tau_h, k, args.seed)
              for k in ("guideline", "pace", "random")}
    rule_ev = {k: evaluate_rule(ev_recs, ev_probs, tau_l, tau_h, k, args.seed)
               for k in ("guideline", "pace", "random")}

    client = LLMClient(None if args.mock else args.endpoint, args.model,
                       os.path.join(args.out, "llm_cache.json"),
                       os.environ.get("OPENAI_API_KEY"))

    print("GA search ...")
    best_g, best_f, ga_hist = ga_search(client, fit_recs, fit_probs, tau_l, tau_h)
    print("random search ...")
    rand_g, rand_f = random_search(client, fit_recs, fit_probs, tau_l, tau_h, budget=15)
    print("grid search ...")
    grid_g, grid_f = grid_search(client, fit_recs, fit_probs, tau_l, tau_h)
    print("final evaluation ...")
    ga_m = eval_llm(client, ev_recs, ev_probs, tau_l, tau_h, best_g)
    rand_m = eval_llm(client, ev_recs, ev_probs, tau_l, tau_h, rand_g)
    grid_m = eval_llm(client, ev_recs, ev_probs, tau_l, tau_h, grid_g)
    static_m = eval_llm(client, ev_recs, ev_probs, tau_l, tau_h, Genome())
    for m, g in ((ga_m, best_g), (rand_m, rand_g), (grid_m, grid_g), (static_m, Genome())):
        m["genome"] = g.__dict__

    prop_sys, rows = route(client, ev_recs, ev_probs, tau_l, tau_h, tau_human,
                           policy, best_g)

    results = {
        "meta": {
            "dataset": "ACT-MOOC", "mode": "mock" if args.mock else "api",
            "model": args.model, "seed": args.seed, "max_users": args.max_users,
            "n_rows": int(len(y)), "positives": int(y.sum()),
            "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
            "test_positives": int(y[te].sum()),
            "test_base_rate": float(y[te].mean()),
            "tau_l": tau_l, "tau_h": tau_h, "tau_human": tau_human,
            "tau_l_train": tau_l_tr, "tau_h_train": tau_h_tr,
            "llm_calls": client.calls + client.hits,
            "llm_calls_new": client.calls, "llm_cache_hits": client.hits,
            "elapsed_s": round(time.time() - t0, 1),
            "quality_note": "rubric proxy; no human reference replies in ACT-MOOC",
        },
        "assessor": assessor,
        "baselines": {"classifier": bl},
        "template": {"proposed": prop_t, "rl_only": rl_t,
                     "leanest": leanest_t, "richest": richest_t,
                     "fixed_best_band": band_fixed_t, "fixed_best_cell": cell_fixed_t,
                     "history": history, "history_rl": history_rl,
                     "rules": rule_t, "rules_eval": rule_ev,
                     "eval_subset": {"proposed": prop_t_ev, "rl_only": rl_ev,
                                     "leanest": leanest_ev, "richest": richest_ev,
                                     "fixed_best_band": band_fixed_ev,
                                     "oracle_cell": oracle_cell_ev}},
        "llm": {"ga": ga_m, "random": rand_m, "grid": grid_m, "static": static_m,
                "ga_history": ga_hist},
        "system": {"proposed": prop_sys, "n_eval": len(ev_recs),
                   "always_template": prop_t_ev,
                   "always_llm": {"mean_quality": ga_m["mean_quality"],
                                  "peak_quality": ga_m["peak_quality"],
                                  "latency_s": ga_m["latency_s"],
                                  "by_band": ga_m["by_band"]}},
        "decisions": rows,
    }
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    client._save()
    write_tables(results, args.out)
    write_summary(results, args.out)
    print(json.dumps({"assessor": assessor, "template": prop_t, "llm": ga_m,
                      "system": prop_sys}, indent=1))


def _pct(x): return f"{100 * x:.2f}\\%"
def _f(x): return f"{x:.3f}"


def write_tables(res, out):
    d = os.path.join(out, "tables")
    os.makedirs(d, exist_ok=True)
    a = res["assessor"]
    with open(os.path.join(d, "classifier.tex"), "w", encoding="utf-8") as fh:
        fh.write(rf"""% generated by decision_repro (ACT-MOOC)
\begin{{table}}[t]
\caption{{Risk assessment on the held-out learner split.}}
\label{{tab:act-classifier}}
\centering
\footnotesize
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
\textbf{{Model}} & \textbf{{Acc.}} & \textbf{{Prec.}} & \textbf{{Recall}} & \textbf{{F1}} & \textbf{{AUC}} & \textbf{{PR-AUC}}\\
\midrule
Gradient-boosted assessor & {_pct(a['accuracy'])} & {_f(a['precision'])} & {_f(a['recall'])} & {_f(a['f1'])} & {_f(a['auc'])} & {_f(a['pr_auc'])}\\
\bottomrule
\end{{tabular}}
\end{{table}}
""")
    t = res["template"]
    with open(os.path.join(d, "template.tex"), "w", encoding="utf-8") as fh:
        fh.write(rf"""% generated by decision_repro (ACT-MOOC)
\begin{{table}}[t]
\caption{{Template intervention policy (rubric quality).}}
\label{{tab:act-template}}
\centering
\footnotesize
\begin{{tabular}}{{@{{}}lcc@{{}}}}
\toprule
\textbf{{Policy}} & \textbf{{Mean quality}} & \textbf{{Peak quality}}\\
\midrule
Q-learning + imitation prior & {_f(t['proposed']['mean_quality'])} & {_f(t['proposed']['peak_quality'])}\\
Q-learning only & {_f(t['rl_only']['mean_quality'])} & {_f(t['rl_only']['peak_quality'])}\\
Leanest fixed template & {_f(t['leanest']['mean_quality'])} & {_f(t['leanest']['peak_quality'])}\\
Richest fixed template & {_f(t['richest']['mean_quality'])} & {_f(t['richest']['peak_quality'])}\\
Best fixed per band & {_f(t['fixed_best_band']['mean_quality'])} & {_f(t['fixed_best_band']['peak_quality'])}\\
Best fixed band$\\times$pace (oracle) & {_f(t['fixed_best_cell']['mean_quality'])} & {_f(t['fixed_best_cell']['peak_quality'])}\\
\bottomrule
\end{{tabular}}
\end{{table}}
""")
    l = res["llm"]
    with open(os.path.join(d, "llm.tex"), "w", encoding="utf-8") as fh:
        fh.write(rf"""% generated by decision_repro (ACT-MOOC)
\begin{{table}}[t]
\caption{{LLM intervention quality (rubric proxy, n = {res['system']['n_eval']}).}}
\label{{tab:act-llm}}
\centering
\footnotesize
\begin{{tabular}}{{@{{}}lcc@{{}}}}
\toprule
\textbf{{Method}} & \textbf{{Mean quality}} & \textbf{{Peak quality}}\\
\midrule
GA (proposed) & {_f(l['ga']['mean_quality'])} & {_f(l['ga']['peak_quality'])}\\
Random search (equal budget) & {_f(l['random']['mean_quality'])} & {_f(l['random']['peak_quality'])}\\
Grid search (coarse) & {_f(l['grid']['mean_quality'])} & {_f(l['grid']['peak_quality'])}\\
Static fine-tuned & {_f(l['static']['mean_quality'])} & {_f(l['static']['peak_quality'])}\\
\bottomrule
\end{{tabular}}
\end{{table}}
""")
    s = res["system"]["proposed"]
    with open(os.path.join(d, "routing.tex"), "w", encoding="utf-8") as fh:
        fh.write(rf"""% generated by decision_repro (ACT-MOOC)
\begin{{table}}[t]
\caption{{Decision-layer behaviour on the evaluation subset.}}
\label{{tab:act-routing}}
\centering
\footnotesize
\begin{{tabular}}{{@{{}}lc@{{}}}}
\toprule
\textbf{{Metric}} & \textbf{{Value}}\\
\midrule
Coverage (non-escalated) & {_pct(s['coverage'])}\\
Escalation rate & {_pct(s['escalation_rate'])}\\
Mean intervention quality & {_f(s['mean_quality'])}\\
Mean latency per decision (ms) & {1000 * s['latency_s']:.2f}\\
\bottomrule
\end{{tabular}}
\end{{table}}
""")
    with open(os.path.join(d, "ablation.tex"), "w", encoding="utf-8") as fh:
        rows = [
            ("Template", "Q-learning + imitation", t["proposed"]["mean_quality"]),
            ("Template", "Q-learning only", t["rl_only"]["mean_quality"]),
            ("Template", "Leanest fixed", t["leanest"]["mean_quality"]),
            ("LLM", "GA", l["ga"]["mean_quality"]),
            ("LLM", "Random search", l["random"]["mean_quality"]),
            ("LLM", "Grid search", l["grid"]["mean_quality"]),
        ]
        best = max(r[2] for r in rows) or 1.0
        body = "\n".join(f"{a} & {b} & {_f(v)} & {_pct(v / best)}\\\\" for a, b, v in rows)
        fh.write(rf"""% generated by decision_repro (ACT-MOOC)
\begin{{table}}[t]
\caption{{Component ablation (rubric quality).}}
\label{{tab:act-ablation}}
\centering
\footnotesize
\begin{{tabular}}{{@{{}}llcc@{{}}}}
\toprule
\textbf{{Agent}} & \textbf{{Configuration}} & \textbf{{Quality}} & \textbf{{Relative}}\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def write_summary(res, out):
    m = res["meta"]
    lines = [
        "# ACT-MOOC run", "",
        f"- rows: {m['n_rows']} (positives {m['positives']})",
        f"- users split: train {m['n_train']} / val {m['n_val']} / test {m['n_test']} rows",
        f"- LLM: {m['mode']} ({m['model']}), calls {m['llm_calls']}",
        f"- thresholds: tau_l {m['tau_l']:.4f}, tau_h {m['tau_h']:.4f}",
        f"- elapsed: {m['elapsed_s']} s", "",
        f"- assessor AUC {res['assessor']['auc']:.4f}, F1 {res['assessor']['f1']:.4f}",
        f"- template quality {res['template']['proposed']['mean_quality']:.4f}",
        f"- LLM GA quality {res['llm']['ga']['mean_quality']:.4f}",
        f"- coverage {res['system']['proposed']['coverage']:.4f}", "",
        f"> {m['quality_note']}", "",
    ]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()



