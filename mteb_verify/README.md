# Verifying chopper-0.31B on MTEB (results#870)

One command reruns the 8 submitted reranking tasks with the released model and checks the training data for test leakage:

```bash
git clone https://github.com/wiiiktor/chopper_demo
bash chopper_demo/mteb_verify/verify.sh            # all = leak + mteb
bash chopper_demo/mteb_verify/verify.sh mteb       # only the MTEB rerun
SMOKE=1 bash chopper_demo/mteb_verify/verify.sh    # ~5 min test on one task
```

| Step | What it does | Output |
|---|---|---|
| `leak` | Downloads every training file of all 3 stages (211,577 rows, [wiiiktor/chopper_demo](https://huggingface.co/datasets/wiiiktor/chopper_demo) at the commit the model was trained on) and compares them with the 8 tasks: queries equal to a training question, and queries/documents whose word 8-grams appear in training passages | `leak.json`, `leak.log` |
| `mteb` | Reruns the 8 tasks with `wiiiktor/chopper-0.31B` from the Hub through mteb's reference wrapper (`mteb==2.27.36`, `chopper-rag==0.1.11`), default settings, and prints each score next to the PR's | `mteb.log`, `mteb/` |

## Time

| Step | RTX 3090 (measured) | H100 (estimate) |
|---|---|---|
| setup (venv) | ~5 min | ~5 min |
| leak check (CPU, 8 workers) | 18 min | ~15–20 min |
| MTEB, 8 tasks | ~100 min | ~40 min |

## Result on an RTX 3090

The rerun matches the submitted files to 4 decimals on all 8 tasks:

| Task | Rerun | PR #870 |
|---|---|---|
| SyntecReranking | 0.8398 | 0.8398 |
| AskUbuntuDupQuestions | 0.6520 | 0.6520 |
| StackOverflowDupQuestions | 0.6873 | 0.6873 |
| VoyageMMarcoReranking | 0.7660 | 0.7660 |
| RuBQReranking | 0.8155 | 0.8155 |
| AlloprofReranking | 0.7377 | 0.7377 |
| WikipediaRerankingMultilingual | 0.9645 | 0.9645 |
| T2Reranking (dev) | 0.6679 | 0.6679 |

Leakage: no test query equals a training question, and no query appears in training together with its positive document. The documents with at least half their 8-grams in training are shared boilerplate or Wikipedia text:

| Task | Documents ≥ 50% in training | Positives ≥ 50% in training |
|---|---|---|
| WikipediaRerankingMultilingual | 386 / 216,000 | 43 / 24,000 |
| T2Reranking | 84 / 97,422 | 9 / 44,444 |
| StackOverflowDupQuestions | 73 / 89,470 | 5 / 3,467 |
| AskUbuntuDupQuestions | 1 / 7,220 | 1 / 1,975 |
| VoyageMMarcoReranking | 4 / 53,375 | 0 / 2,175 |
| Syntec, RuBQ, Alloprof | 0 | 0 |

`leak.json` has the counts per task plus examples of the matched documents and queries.
