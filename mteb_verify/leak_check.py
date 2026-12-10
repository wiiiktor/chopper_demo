"""Leakage check: chopper-0.31B training data vs the 8 MTEB reranking tasks of embeddings-benchmark/results#870.

Training data = every row the released model was trained on, all three stages, from the public dataset
huggingface.co/datasets/wiiiktor/chopper_demo (the files trained on, byte for byte):
  stage 1  benchmark_chains/ctx_train{,2,3}, wikipedia_chains/ctx_wtrain   54,000 rows
  stage 2  rerank_set/ctx_rrfull                                            54,923 rows
  stage 3  final_mix/train/ctx_*  (10 files)                               102,654 rows
Each row = one question + its passages. Validation files are not trained on and are not scanned.

For every task (test split; T2Reranking: dev) it reports
  - queries whose normalised text equals a training question
  - queries / documents / positive documents with >= 50% of their word 8-grams found in training passages
  - "pairs": a query that is a training question AND whose positive document is in the training passages
Text is lowercased and split into letter/digit runs; Chinese, Japanese and Korean characters count as one token each.
Short texts (5-7 tokens, no CJK) are matched as one whole run; shorter ones (and CJK under 8 characters, e.g. '联系方式')
match boilerplate everywhere, so they are counted as 'too short' and not tested. Gram hashes are 64-bit; collisions are negligible at this size.

usage: python leak_check.py OUT.json [--tasks A,B] [--max-rows N] [--workers 8]
"""
import argparse, json, os, re, sys, time
from multiprocessing import get_context

import numpy as np

TASKS = ["SyntecReranking", "AskUbuntuDupQuestions", "StackOverflowDupQuestions", "VoyageMMarcoReranking",
         "RuBQReranking", "AlloprofReranking", "WikipediaRerankingMultilingual", "T2Reranking"]
TRAIN = (["benchmark_chains/ctx_train.jsonl", "benchmark_chains/ctx_train2.jsonl", "benchmark_chains/ctx_train3.jsonl",
          "wikipedia_chains/ctx_wtrain.jsonl", "rerank_set/ctx_rrfull.jsonl"] +
         [f"final_mix/train/ctx_{k}.jsonl" for k in "cm8k hpq mhret mhtrain2 mqu msc qasper rrfull20 rrfull20b w2".split()])
N, SHORT = 8, 5
CJK = "぀-ヿ㐀-䶿一-鿿가-힯豈-﫿"
CJK_RE = re.compile(f"[{CJK}]")
TOK = re.compile(f"[{CJK}]|[^\\W_{CJK}]+", re.U)
MUL = np.uint64(0x9E3779B97F4A7C15)


def toks(s):
    return TOK.findall((s or "").lower())


def grams_batch(tok_lists, n):
    """64-bit hashes of every n-gram inside each list; returns (hashes, index of the list each gram came from)."""
    lens = np.fromiter((len(t) for t in tok_lists), dtype=np.int64, count=len(tok_lists))
    if lens.sum() == 0:
        return np.zeros(0, np.uint64), np.zeros(0, np.int64)
    w = np.fromiter((hash(x) for t in tok_lists for x in t), dtype=np.int64, count=int(lens.sum())).view(np.uint64)
    owner = np.repeat(np.arange(len(tok_lists)), lens)
    m = len(w) - n + 1
    if m <= 0:
        return np.zeros(0, np.uint64), np.zeros(0, np.int64)
    g = np.zeros(m, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            g = g * MUL + w[j:j + m]
    ok = owner[:m] == owner[n - 1:n - 1 + m]
    return g[ok], owner[:m][ok]


def text_grams(texts):
    """per text: (array of gram hashes, n used). Texts of >= N tokens use N-grams; 4..N-1 tokens: the whole run."""
    T = [toks(x) for x in texts]
    out = [None] * len(T)
    g, o = grams_batch(T, N)
    order = np.argsort(o, kind="stable"); g, o = g[order], o[order]
    cut = np.searchsorted(o, np.arange(len(T) + 1))
    for i, t in enumerate(T):
        if len(t) >= N:
            out[i] = (g[cut[i]:cut[i + 1]], N)
        elif len(t) >= SHORT and not CJK_RE.search("".join(t)):
            out[i] = (grams_batch([t], len(t))[0], len(t))
        else:
            out[i] = (np.zeros(0, np.uint64), 0)
    return out


def load_task(name):
    import mteb
    t = mteb.get_task(name); t.load_data()
    docs, qs, pos = {}, {}, {}
    for sub, d in t.dataset.items():
        for split, s in d.items():
            for r in s["corpus"]:
                docs[(sub, r["id"])] = ((r.get("title") or "") + " " + (r.get("text") or "")).strip()
            for r in s["queries"]:
                qs[(sub, r["id"])] = r["text"] if isinstance(r["text"], str) else " ".join(r["text"])
            for q, rel in s["relevant_docs"].items():
                pos.setdefault((sub, q), set()).update((sub, k) for k, v in rel.items() if v > 0)
    return docs, qs, pos


NEED = None  # sorted uint64 array, inherited by the forked workers
NS = ()


def scan(args):
    path, start, count = args
    seen, qs = [], set()
    with open(path) as f:
        for i, line in enumerate(f):
            if i < start:
                continue
            if i >= start + count:
                break
            d = json.loads(line)
            qs.add(" ".join(toks(d.get("question", ""))))
            P = [toks(p["text"]) for p in d.get("passages", [])]
            for n in NS:
                g, _ = grams_batch(P, n)
                if len(g):
                    k = np.searchsorted(NEED, g)
                    k[k == len(NEED)] = 0
                    seen.append(g[NEED[k] == g])
    return (np.unique(np.concatenate(seen)) if seen else np.zeros(0, np.uint64)), qs


def main():
    global NEED, NS
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--max-rows", type=int, default=0, help="smoke test: scan only the first N rows of each training file")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--data", default="", help="local copy of the dataset (default: download from the Hub)")
    ap.add_argument("--revision", default="e9955f283acb389c6f7774621c1c60cca3aa27c2", help="dataset commit (the one the model was trained on)")
    A = ap.parse_args()
    t0 = time.time()
    if A.data:
        files = [os.path.join(A.data, f) for f in TRAIN]
    else:
        from huggingface_hub import hf_hub_download
        files = [hf_hub_download("wiiiktor/chopper_demo", f, repo_type="dataset", revision=A.revision) for f in TRAIN]

    # 1. task side
    task, need, ns = {}, [], {N}
    for name in A.tasks.split(","):
        docs, qs, pos = load_task(name)
        dk, qk = list(docs), list(qs)
        DG = dict(zip(dk, text_grams([docs[k] for k in dk])))
        QG = dict(zip(qk, text_grams([qs[k] for k in qk])))
        for g, n in list(DG.values()) + list(QG.values()):
            if n:
                need.append(g); ns.add(n)
        task[name] = dict(docs=docs, qs=qs, pos=pos, DG=DG, QG=QG)
        print(f"[{time.time()-t0:5.0f}s] {name}: {len(docs)} docs, {len(qs)} queries, "
              f"{sum(len(v) for v in pos.values())} positives", flush=True)
    NEED = np.unique(np.concatenate(need)); NS = tuple(sorted(ns))
    print(f"[{time.time()-t0:5.0f}s] {len(NEED):,} distinct task grams, n in {NS}", flush=True)

    # 2. training side (forked workers share NEED)
    jobs = []
    for f in files:
        rows = sum(1 for _ in open(f))
        rows = min(rows, A.max_rows) if A.max_rows else rows
        step = max(1, rows // (A.workers * 4))
        jobs += [(f, s, min(step, rows - s)) for s in range(0, rows, step)]
    seen, tq, nrow = [], set(), 0
    with get_context("fork").Pool(A.workers) as pool:  # fork: workers share NEED and the str hash seed
        for k, (s, q) in enumerate(pool.imap_unordered(scan, jobs)):
            seen.append(s); tq |= q
            if (k + 1) % max(1, len(jobs) // 20) == 0:
                print(f"[{time.time()-t0:5.0f}s] training chunks {k+1}/{len(jobs)}", flush=True)
    nrow = sum(c for _, _, c in jobs)
    SEEN = np.unique(np.concatenate(seen)) if seen else np.zeros(0, np.uint64)
    print(f"[{time.time()-t0:5.0f}s] scanned {nrow:,} training rows, {len(tq):,} distinct training questions", flush=True)

    def share(g):  # SEEN is sorted: binary search (np.isin would re-sort SEEN on every call)
        if not len(g) or not len(SEEN):
            return 0.0
        k = np.searchsorted(SEEN, g); k[k == len(SEEN)] = 0
        return float((SEEN[k] == g).mean())

    # 3. report
    out = {"train_files": TRAIN, "train_rows_scanned": nrow, "ngram": N, "tasks": {}}
    print(f"\n{'task':32} {'docs':>8} {'short':>7} {'docs>=50%':>10} {'pos>=50%':>14} {'queries':>8} {'q=train q':>10} "
          f"{'q>=50%':>7} {'pairs':>6}")
    for name, T in task.items():
        dshare = {k: share(g) for k, (g, n) in T["DG"].items() if n}
        hit = {k for k, v in dshare.items() if v >= 0.5}
        allpos = set().union(*T["pos"].values()) if T["pos"] else set()
        qexact = {k for k, q in T["qs"].items() if " ".join(toks(q)) in tq}
        qhalf = {k for k, (g, n) in T["QG"].items() if n and share(g) >= 0.5}
        pairs = [k for k in qexact if T["pos"].get(k, set()) & hit]
        ex = sorted(hit, key=lambda k: -dshare[k])[:5]
        r = dict(docs=len(T["docs"]), docs_too_short=sum(not n for _, n in T["DG"].values()), docs_half=len(hit), docs_any=sum(v > 0 for v in dshare.values()),
                 positives=len(allpos), positives_half=len(allpos & hit), queries=len(T["qs"]),
                 queries_equal_train_question=len(qexact), queries_half_in_passages=len(qhalf), pairs=len(pairs),
                 examples=[dict(subset=k[0], doc=k[1], share=round(dshare[k], 2), text=T["docs"][k][:160]) for k in ex],
                 query_examples=[dict(subset=k[0], query=T["qs"][k][:160]) for k in list(qexact)[:5]])
        out["tasks"][name] = r
        print(f"{name:32} {r['docs']:>8} {r['docs_too_short']:>7} {r['docs_half']:>10} {r['positives_half']:>6}/{r['positives']:<7} "
              f"{r['queries']:>8} {r['queries_equal_train_question']:>10} {r['queries_half_in_passages']:>7} {r['pairs']:>6}")
    json.dump(out, open(A.out, "w"), indent=1, ensure_ascii=False)
    print(f"\nexamples of matched documents and queries: {A.out}\nLEAK CHECK DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
