# AdapTutor — Reproduction Package

Code and artefacts for the experimental section of

> **AdapTutor: An Evolving Dual-Agent Framework for Timely Support in Educational Forums**

This package contains the **exact pipeline that produced every number in Section 5** of the
manuscript: the risk assessor, the capacity-band router, the nine-template Q-policy, the
genetic search over decoding parameters, the rubric scorer, and the two result figures.
Tables in the paper are written by this code, not transcribed by hand.

```
AdapTutor_reproduction/
├── README.md
├── requirements.txt
├── code/
│   ├── run_act.py      # experiment driver: assessor, routing, template agent, LLM agent, GA
│   ├── actmooc.py      # ACT-MOOC loader, causal features, nine templates, rubric, Q-learning
│   └── core.py         # stdlib helpers (readability, sentiment, tokenisation, verifier)
├── data/
│   └── act-mooc.csv.gz # public ACT-MOOC release (411,749 actions, 7,047 learners)
├── results/
│   ├── results.json    # every metric, threshold, and per-decision row
│   ├── llm_cache.json  # 488 cached prompt–genome pairs (lets you rerun offline, free)
│   ├── summary.md
│   └── tables/*.tex    # the five LaTeX tables
└── figures/
    ├── make_figs.py    # regenerates the two result figures from results.json
    ├── template_evolving.png
    └── llm_evolving.png
```

## Reported results (Section 5)

Seed 13, 1,500 sampled learners, 86,638 causal-prefix actions (59,502 / 15,281 / 11,855 by
learner), test base rate 1.20%, 60 case-controlled evaluation cases.

| Block | Result |
|---|---|
| Risk assessor (histogram boosting, 14 causal features) | AUC 0.778, PR-AUC 0.061, P@1% 0.136, F1 0.130, Acc 98.0%, threshold 0.85 |
| Capacity bands | τ_L = 0.716, τ_H = 0.860, human escalation at 0.889 |
| Template agent (QL + IL warm start) | 0.721 mean / 0.884 peak rubric quality; best fixed template 0.687; pace rule 0.710; guideline rule 0.700; random 0.624 |
| LLM agent (GA over gpt-4o-mini decoding) | 0.594 mean / 0.874 peak; random search 0.593/0.862; coarse grid 0.591/0.869; static genome 0.592/0.694 |
| Routed system | 0.753 mean quality, 78.3% coverage, 21.7% escalation, 30/17/13 template/LLM/human |

`results/results.json → meta.llm_calls_new` and `meta.llm_cache_hits` separate live API calls
from cache hits, so a run that degrades to synthetic text is visible in the record.

## Requirements

Python 3.9+ with `numpy` and `scikit-learn` (the figures additionally need `matplotlib`):

```
pip install -r requirements.txt
```

The shipped `results/llm_cache.json` covers all 561 generations, so **no API key and no
network are needed** to reproduce the reported numbers.

## Quick start

From the package root:

```
python code/run_act.py --data data/act-mooc.csv.gz --max-users 1500 --eval-n 60 ^
    --endpoint https://api.openai.com/v1/chat/completions --model gpt-4o-mini ^
    --out results/rerun
```
(`^` is the Windows line continuation; use `\` on macOS/Linux.)

Copy the cache first so the run is offline and free:

```
mkdir results\rerun
copy results\llm_cache.json results\rerun\llm_cache.json
```

Expected: ~165 s on a laptop, exit code 0, and numbers identical to `results/results.json`
(`llm_calls_new: 0`, `llm_cache_hits: 561`).

Fast pipeline smoke test without the cached generations (numbers are the **mock** LLM's,
not the paper's):

```
python code/run_act.py --data data/act-mooc.csv.gz --max-users 300 --eval-n 30 --mock --out results/mock
```

Regenerate the figures:

```
python figures/make_figs.py
```

## What the code does

1. **Sampling and features** (`actmooc.load_actions`, `build_states`) — sample learners,
   build each state from the causal prefix only, so no future action leaks into a feature;
   split by learner (70/15/15).
2. **Risk assessor** (`run_act.fit_assessor`) — histogram gradient boosting (200 iterations,
   lr 0.08, 31 leaves, L2 0.1, class balanced); the threshold is tuned on validation.
   Five baselines (gradient boosting, extra trees, logistic regression, random forest, MLP)
   are fitted on identical features and splits.
3. **Routing** (`actmooc.route`) — capacity bands from the 95th/99th score percentiles of the
   test cohort, with escalation at the 99.5th percentile.
4. **Template agent** (`actmooc.QPolicy`, `GUIDELINE`) — Q-learning over band × pace states
   with nine band-scoped templates, warm-started by behavioural cloning of the guideline;
   compared with the pace rule, the guideline rule, uniform random selection and the best and
   worst fixed templates.
5. **LLM agent** (`run_act.GeneticSearch`) — GA over `(temperature, max_tokens, top_p)` with
   population 5 over 3 generations, elitism, uniform crossover and 20% mutation; compared with
   equal-budget random search, a coarse grid and a static genome.
6. **Scoring** (`actmooc.intervention_quality`) — fixed rubric: band relevance 0.30, readability
   closeness to grade 9 0.15, length closeness to 30 tokens 0.15, empathy 0.20, state fit 0.20.
7. **Verification** (`core.SemanticLayer.verify`) — every released message is checked for
   invented deadlines, grades or policies; all 60 pass.

## Data

`data/act-mooc.csv.gz` is the public ACT-MOOC release (Hancox & Relton, ISMIS 2022). It has no
post text and no human reference replies, so the paper's intervention quality is an explicit
rubric proxy, not a learning outcome, and the urgency-from-language path of the framework is
not exercised here. Please cite the original dataset paper alongside this work if you
redistribute the data.

## Notes and limits

- **Seeds.** One seed (13) and one sample of 1,500 learners. Differences between conditions are
  reported as gaps, not as significance tests.
- **Case-controlled evaluation.** The 60 decision cases are 30 high / 20 medium / 10 low, so
  coverage and escalation rates describe that subset, not the population.
- **Latency.** Generations come from a prompt cache, so reported latency is cache-hit latency,
  useful only for comparing agent cost.
- **Earlier scaffold.** The Stanford-MOOC forum scaffolding used in an earlier draft is not part
  of this package; the ACT-MOOC pipeline above is what the current manuscript reports.

## Citation

```
@inproceedings{zhang2026adaptutor,
  title     = {AdapTutor: An Evolving Dual-Agent Framework for Timely Support in Educational Forums},
  author    = {Zhang, Y. and others},
  booktitle = {Proceedings of the International Conference on Artificial Intelligence in Education (AIED)},
  year      = {2026}
}
```
