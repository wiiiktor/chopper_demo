#!/usr/bin/env python3
"""Retrieve -> rerank with the chopper on MTEB's HotpotQAHardNegatives (multi-hop questions over Wikipedia).

Two stages:
  1. a first-stage retriever picks the top 100 of the 225,621 Wikipedia passages for each question;
  2. the chopper reranks those 100 in rounds (blocks of 50 -> best 25 of each read together -> best 10 read once more),
     which is what `Chopper.rerank()` does by default for lists longer than 50.

Prints NDCG@10 and Recall@10/@100 for the first stage alone and after the chopper, the same metric MTEB reports.

First stage (--first-stage):
  uibk     the top 100 of uibk-embedding-v1 that our MTEB submission used, shipped next to this script (default;
           no retrieval to run, reproduces NDCG@10 0.876)
  bm25     BM25 over the corpus, on CPU (pip install bm25s)
  <model>  any sentence-transformers embedding model, e.g. BAAI/bge-small-en-v1.5 (a GPU helps: 225k passages)
  file.json  your own retriever's output: {"query_id": ["doc_id", ...], ...}, best first

usage:
  pip install chopper-rag datasets
  python run.py                          # all 1,000 questions, ~30-40 min on an RTX 3090
  python run.py --limit 100              # a quick check
  python run.py --first-stage bm25 --limit 200
"""
import argparse, gzip, json, math, os, time

DATA, REV = "mteb/HotpotQA_test_top_250_only_w_correct-v2", "617612fa63afcb60e3b134bed8b7216a99707c37"
HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--first-stage", default="uibk", help="uibk | bm25 | <sentence-transformers model> | <file.json>")
ap.add_argument("--top", type=int, default=100, help="candidates per question handed to the chopper")
ap.add_argument("--limit", type=int, default=0, help="only the first N questions (0 = all 1,000)")
ap.add_argument("--variant", default="base", help="chopper variant: base (0.31B) or small (0.14B)")
ap.add_argument("--out", default="", help="write the reranked lists and metrics to this JSON file")
A = ap.parse_args()


def load():
    from datasets import load_dataset
    corpus = load_dataset(DATA, "corpus", revision=REV, split="test")
    queries = load_dataset(DATA, "queries", revision=REV, split="test")
    qrels = load_dataset(DATA, "default", revision=REV, split="test")
    docs = {r["_id"]: (r["title"] + " " + r["text"]).strip() if r["title"] else r["text"] for r in corpus}  # as MTEB joins them
    qs = {r["_id"]: r["text"] for r in queries}
    rel = {}
    for r in qrels:
        if r["score"] > 0:
            rel.setdefault(r["query-id"], {})[r["corpus-id"]] = r["score"]
    return docs, qs, rel


def first_stage(name, docs, qs, k):
    if name == "uibk":
        with gzip.open(os.path.join(HERE, "uibk-embedding-v1_top100.json.gz"), "rt") as f:
            return {q: v[:k] for q, v in json.load(f).items() if q in qs}
    if name.endswith(".json"):
        return {q: v[:k] for q, v in json.load(open(name)).items() if q in qs}
    ids = list(docs)
    if name == "bm25":
        import bm25s
        index = bm25s.BM25()
        index.index(bm25s.tokenize([docs[i] for i in ids], stopwords="en", show_progress=False), show_progress=False)
        qids = list(qs)
        res, _ = index.retrieve(bm25s.tokenize([qs[q] for q in qids], stopwords="en", show_progress=False), k=k, show_progress=False)
        return {q: [ids[j] for j in row] for q, row in zip(qids, res)}
    from sentence_transformers import SentenceTransformer        # any embedding model
    import torch
    m = SentenceTransformer(name, device="cuda" if torch.cuda.is_available() else "cpu")
    qids = list(qs)
    qe = m.encode([qs[q] for q in qids], prompt_name="query" if "query" in (m.prompts or {}) else None,
                  normalize_embeddings=True, convert_to_tensor=True, batch_size=128)
    de = m.encode([docs[i] for i in ids], normalize_embeddings=True, convert_to_tensor=True, batch_size=128,
                  show_progress_bar=True)
    top = torch.topk(qe @ de.T, k, dim=1).indices.tolist()
    return {q: [ids[j] for j in row] for q, row in zip(qids, top)}


def ndcg10(ranked, rel):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(rel.values(), reverse=True)[:10]))
    return dcg / ideal if ideal else 0.0


def recall(ranked, rel, k):
    return len(set(ranked[:k]) & set(rel)) / len(rel)


def report(label, runs, rel):
    n = len(runs)
    print(f"{label:<34} NDCG@10 {sum(ndcg10(runs[q], rel[q]) for q in runs) / n:.4f}   "
          f"Recall@10 {sum(recall(runs[q], rel[q], 10) for q in runs) / n:.4f}   "
          f"Recall@{A.top} {sum(recall(runs[q], rel[q], A.top) for q in runs) / n:.4f}   ({n} questions)")


print("loading HotpotQAHardNegatives (225,621 passages, 1,000 questions) ...", flush=True)
docs, qs, rel = load()
qs = {q: t for q, t in qs.items() if q in rel}
if A.limit:
    qs = dict(list(qs.items())[:A.limit])
print(f"first stage: {A.first_stage}", flush=True)
cand = first_stage(A.first_stage, docs, qs, A.top)
report(f"first stage ({A.first_stage})", cand, rel)

from chopper_rag import Chopper
chopper = Chopper.from_pretrained(variant=A.variant)
out, t0 = {}, time.time()
for n, (q, ids) in enumerate(cand.items(), 1):
    ranking = chopper.rerank(qs[q], [docs[d] for d in ids])        # [(index, relevance), ...] best first
    out[q] = [ids[i] for i, _ in ranking]
    if n % 50 == 0 or n == len(cand):
        print(f"  reranked {n}/{len(cand)}  {(time.time() - t0) / n:.2f} s/question", flush=True)
report(f"+ chopper-{A.variant} rerank", out, rel)

if A.out:
    json.dump({"first_stage": A.first_stage, "top": A.top, "variant": A.variant,
               "ndcg_at_10": sum(ndcg10(out[q], rel[q]) for q in out) / len(out), "ranked": out}, open(A.out, "w"))
    print("wrote", A.out)
