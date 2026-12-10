"""Rerun the 8 MTEB reranking tasks of embeddings-benchmark/results#870 and compare with the submitted scores.

  python mteb_rerun.py wiiiktor/chopper-0.31B OUT_DIR            # the released model, from the Hub
  python mteb_rerun.py path/to/model_dir OUT_DIR                  # a retrained model: model_dir/mmbert-base/
  python mteb_rerun.py ... --tasks SyntecReranking,AskUbuntuDupQuestions

Uses mteb's own reference implementation (mteb.models.model_implementations.chopper_models) with its default
settings, the ones the submitted files were made with: window_chars 900, block 50, keep 25, reread 10.
"""
import argparse, json, time

import mteb

SUBMITTED = {  # main_score in the PR files (mean over subsets; T2Reranking has only a dev split)
    "SyntecReranking": 0.8398, "AskUbuntuDupQuestions": 0.6520, "StackOverflowDupQuestions": 0.6873,
    "VoyageMMarcoReranking": 0.7660, "RuBQReranking": 0.8155, "AlloprofReranking": 0.7377,
    "WikipediaRerankingMultilingual": 0.9645, "T2Reranking": 0.6679,
}

ap = argparse.ArgumentParser()
ap.add_argument("model", help="wiiiktor/chopper-0.31B, or a local directory holding mmbert-base/")
ap.add_argument("out")
ap.add_argument("--tasks", default=",".join(SUBMITTED))
A = ap.parse_args()

meta = mteb.get_model_meta("wiiiktor/chopper-0.31B")
if A.model == meta.name:
    model = mteb.get_model(meta.name)
else:  # same wrapper and settings, weights from the local directory
    from mteb.models.model_implementations.chopper_models import ChopperWrapper
    model = ChopperWrapper(A.model)
    model.mteb_model_meta = meta.model_copy(update={"name": "local/chopper-retrained", "revision": "local"})

rows = []
for name in A.tasks.split(","):
    t0 = time.time()
    res = mteb.evaluate(model, mteb.get_tasks(tasks=[name]), cache=mteb.ResultCache(A.out), overwrite_strategy="always")
    s = [x["main_score"] for tr in res.task_results for sp in tr.scores.values() for x in sp]
    score = sum(s) / len(s)
    rows.append((name, score, SUBMITTED.get(name), (time.time() - t0) / 60))
    print(f"{name:32} {score:.4f}   submitted {SUBMITTED.get(name, float('nan')):.4f}   {rows[-1][3]:.1f} min", flush=True)

print(f"\n{'task':32} {'rerun':>7} {'PR #870':>8} {'diff':>7}")
for name, sc, sub, _ in rows:
    print(f"{name:32} {sc:7.4f} {sub:8.4f} {sc - sub:+7.4f}")
json.dump([dict(task=n, rerun=round(s, 4), submitted=u, minutes=round(m, 1)) for n, s, u, m in rows],
          open(f"{A.out}/summary.json", "w"), indent=1)
print("MTEB RERUN DONE")
