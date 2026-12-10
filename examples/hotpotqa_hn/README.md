# Retriever + Chopper on MTEB HotpotQA (hard negatives)

A complete two-stage pipeline on a public benchmark, in one script:

```
question ─► first-stage retriever: top 100 of 225,621 Wikipedia passages ─► Chopper reranks them ─► top 10
```

[HotpotQAHardNegatives](https://huggingface.co/datasets/mteb/HotpotQA_test_top_250_only_w_correct-v2) is MTEB's
version of HotpotQA: 1,000 multi-hop questions, each with 2 gold Wikipedia paragraphs, scored by NDCG@10.

```bash
pip install chopper-rag datasets
python run.py                    # reproduces our MTEB submission: NDCG@10 0.810 -> 0.876
python run.py --limit 100        # a quick check, ~1-2 min on a GPU
python run.py --first-stage bm25 # no first-stage model at all (pip install bm25s)
```

## Results (all 1,000 questions, RTX 3090)

| first stage | first stage alone, NDCG@10 | + Chopper rerank of its top 100 | Recall@100 of the first stage |
|---|---|---|---|
| uibk-embedding-v1 (top 100 shipped here) | 0.810 | **0.876** | 0.936 |
| BM25 (`bm25s`, English stopwords) | 0.585 | **0.793** | 0.829 |

The best single model on the MTEB board for this task is gemini-embedding-001 at 0.870 (December 2026).
Reranking takes 0.6–0.7 s per question (100 candidates) on an RTX 3090, ~12 minutes for all 1,000.
The chopper cannot bring back what the first stage missed: its ceiling is the first stage's Recall@100.

## Use your own retriever

```bash
python run.py --first-stage BAAI/bge-small-en-v1.5   # any sentence-transformers model (a GPU helps: 225k passages)
python run.py --first-stage my_run.json              # {"query_id": ["doc_id", ...]} best first, from any retriever
```

In your own code the second stage is one call; lists longer than 50 are ranked in rounds automatically:

```python
from chopper_rag import Chopper
chopper = Chopper.from_pretrained(variant="base")
ranking = chopper.rerank(question, passages)   # [(passage_index, relevance), ...] best first
```

## How the rounds work

A relevance score is relative to the passages read in the same pass, so 100 candidates are not split into two
independent passes. `Chopper.rerank()` reads them in blocks of 50 (in the retriever's order), keeps the best 25 of each,
reads those 50 together, then reads the best 10 once more. One plain ranking of the same 100 scores 0.835; the rounds
give 0.876. Details and the other splits we tried: [DETAILS.md](../../docs/DETAILS.md#mteb-submission-ranking-long-candidate-lists-in-rounds).

## Caveats

- The chopper's training data includes HotpotQA's **train** split; this benchmark uses its test questions.
- The two-stage result is not on the MTEB leaderboard: the board does not list retriever + reranker pipelines under one
  name yet ([results#850](https://github.com/embeddings-benchmark/results/pull/850) was closed for that reason;
  [mteb#5198](https://github.com/embeddings-benchmark/mteb/issues/5198) tracks it). The chopper alone is on the board:
  [results#870](https://github.com/embeddings-benchmark/results/pull/870), #1 on three reranking tasks.
- `uibk-embedding-v1_top100.json.gz` is the first stage of that submission, computed with
  [`scripts/rr/uibk_first_stage.py`](../../scripts/rr/uibk_first_stage.py) (exact ColBERT MaxSim over the whole
  corpus, ~1 h on an RTX 3090), so you can skip it.
