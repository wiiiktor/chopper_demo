"""The chopper: a fine-tuned mmBERT encoder that cuts exact quotes ("chops") out of retrieved passages.

Input to the model, one string of at most 8,192 tokens:

    "Question: <question> [SEP] <passage 1> [SEP] ... [SEP] <passage N>"

Per token the KEEP head gives p(KEEP); the decision head on the first token gives SEARCH (0) / ANSWER (1).
Decoding (the one the published results were measured with): keep passage tokens with p > pred_thr, merge kept runs
separated by <= merge_gap tokens, drop runs shorter than min_run tokens, bridge the single character between two kept
tokens, then map each run back to character offsets of the ORIGINAL passage strings. Finally the chops are snapped
(``snap``): "sentence" (default since 0.1.7: every sentence a chop touches is kept whole, so chops read as complete
sentences; on a held-out set ~4.1% of the text is kept instead of 3.4%), "word" (never cut inside a word; F1 unchanged
vs raw, while 24% of raw chops started or ended mid-word) or "none" (raw token runs, as the published results were measured).

Passages that do not fit into one 8,192-token input are processed in several forward passes: passages are packed
greedily, in order, into groups that fit next to the question; a single passage longer than the whole budget is cut
into windows at token boundaries. Each group is chopped exactly like a single input; chop offsets always refer to the
original passage. The model was trained on inputs of up to ~20 passages of ~1,000 characters, so splitting changes
nothing for typical retriever outputs (16-20 passages fit in one pass).

The same pass also ranks the passages (it can replace a reranker): a passage's relevance is the mean p(KEEP) of its 16
most likely tokens. On a held-out rerank set (8 languages, 16 passages per query) this ranks as well as a dedicated
cross-encoder: nDCG@10 0.973 vs bge-reranker-v2-m3 0.984 and Qwen3-Reranker-4B 0.986, at the speed of bge-reranker-v2-m3.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import torch

DEFAULT_REPO = "wiiiktor/chopper_mmbert"
# "base-pl" = the Polish default: since 0.1.9 the pl-ModernBERT-base chopper (before: mmBERT-base-pl, still "mmbert-base-pl")
VARIANTS = {"base": "mmbert-base", "small": "mmbert-small", "base-pl": "plmodernbert-base", "small-pl": "mmbert-small-pl",
            "plmodernbert-base": "plmodernbert-base", "mmbert-base-pl": "mmbert-base-pl",
            "base-pl-rank": "plmodernbert-base-rank"}     # since 0.1.13: the Polish chopper with a trained ranking head
VARIANT_REPO = {"base-pl-rank": "wiiiktor/chopper-pl"}   # variants that do not live in DEFAULT_REPO
MAX_LEN = 8192
WINDOW_CHARS = 900     # rank passages longer than this by their best window (see Chopper.__init__)
TOURNAMENT = (50, 25, 10)  # rerank long candidate lists in rounds (block, keep per block, final re-read): see Chopper.rerank
TOP_K_TOKENS = 16    # passage relevance = mean p(KEEP) of its TOP_K_TOKENS most likely tokens
RANK_POOL = 24        # variants with a ranking head: windows read together (as in training)
RANK_CHOP_WEIGHT = 0.1   # ... passage score = ranking head + this * log-odds of the mean p(KEEP) of the top tokens
RETRIEVER_MIX = 5.0   # rerank(retriever_scores=...): weight of the chopper's rank next to the first-stage score (chosen on PIRB dev tasks)
_SAFETY = 32          # tokens kept free when packing groups (tokenisation at segment borders may differ slightly)


@dataclass
class Chop:
    """One exact quote: ``passages[passage_index][start:end] == text``."""
    passage_index: int
    start: int
    end: int
    text: str
    score: float | None = None        # mean p(KEEP) over the run's tokens


@dataclass
class ChopResult:
    chops: list[Chop]
    decision: str                     # "ANSWER" (the passages hold the answer) or "SEARCH" (search again)
    p_answer: float                   # p(ANSWER); with several forward passes, the maximum over them
    n_passes: int = 1                 # forward passes used (> 1 when the input did not fit 8,192 tokens)
    texts: list[str] = field(default_factory=list)   # chop texts, in order
    passage_scores: list[float] = field(default_factory=list)   # relevance per input passage (0..1), for ranking

    def ranking(self, top_k: int | None = None) -> list[tuple[int, float]]:
        """(passage_index, relevance), most relevant first: the chopper used as a reranker"""
        r = sorted(enumerate(self.passage_scores), key=lambda x: -x[1])
        return r[:top_k] if top_k else r

    def __iter__(self):
        return iter(self.chops)

    def __len__(self):
        return len(self.chops)


# ------------------------------------------------------------------ snapping chops to words / sentences
SNAPS = ("word", "sentence", "none")
_WORD = re.compile(r"\w")
_SENT_END = re.compile(r"[.!?。！？…]+[\"'”’»)\]]*(?=\s|$)|\n\s*\n|\n(?=\s*[-•*\d])")


def _sentences(text):
    """(start, end) of sentences: ends at . ! ? (plus closing quotes/brackets) before whitespace, blank lines, list items"""
    out, a = [], 0
    for m in _SENT_END.finditer(text):
        b = m.end()
        if text[a:b].strip():
            out.append((a, b))
        a = b
    if text[a:].strip():
        out.append((a, len(text)))
    return out


def snap_chops(chops, passages, mode="word"):
    """extend chops to whole words ("word") or whole sentences ("sentence"); merge chops that then touch or overlap"""
    if mode == "none" or not chops:
        return chops
    sents = {}
    out = []
    for c in chops:
        t = passages[c.passage_index]; a, b = c.start, c.end
        if mode == "sentence":
            ss = sents.setdefault(c.passage_index, _sentences(t))
            a = min([x for x, y in ss if y > a and x <= a] + [a]); b = max([y for x, y in ss if x < b and y >= b] + [b])
        while a > 0 and _WORD.match(t[a - 1]) and _WORD.match(t[a]):
            a -= 1
        while b < len(t) and _WORD.match(t[b - 1]) and _WORD.match(t[b]):
            b += 1
        while a < b and t[a].isspace():
            a += 1
        while b > a and t[b - 1].isspace():
            b -= 1
        if out and out[-1].passage_index == c.passage_index and a <= out[-1].end:
            p = out[-1]; p.end = max(p.end, b); p.text = t[p.start:p.end]
            continue
        out.append(Chop(c.passage_index, a, b, t[a:b], c.score))
    return out


def widen_chops(chops, passages, n=1):
    """add ``n`` whole sentences before and after every chop (same passage), so a kept sentence keeps what its pronouns,
    conditions or negation point to ("This method is not recommended" + the sentence naming the method); merge overlaps"""
    if n <= 0 or not chops:
        return chops
    sents, out = {}, []
    for c in chops:
        t = passages[c.passage_index]; ss = sents.setdefault(c.passage_index, _sentences(t))
        if not ss:
            out.append(c); continue
        i = max([k for k, (x, y) in enumerate(ss) if x <= c.start] + [0])
        j = min([k for k, (x, y) in enumerate(ss) if y >= c.end] + [len(ss) - 1])
        a, b = min(c.start, ss[max(0, i - n)][0]), max(c.end, ss[min(len(ss) - 1, j + n)][1])
        while a < b and t[a].isspace():
            a += 1
        while b > a and t[b - 1].isspace():
            b -= 1
        if out and out[-1].passage_index == c.passage_index and a <= out[-1].end:
            p = out[-1]; p.start = min(p.start, a); p.end = max(p.end, b); p.text = t[p.start:p.end]
            continue
        out.append(Chop(c.passage_index, a, b, t[a:b], c.score))
    return out


# ------------------------------------------------------------------ decoding (identical to the reference operator)
def _runs(m):
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def shape(q, gap=5, mn=4):
    """merge kept runs <= gap tokens apart, drop runs shorter than mn"""
    q = q.copy()
    rr = _runs(q)
    for (a0, b0), (a1, b1) in zip(rr, rr[1:]):
        if a1 - b0 <= gap:
            q[b0:a1] = True
    for a0, b0 in _runs(q):
        if b0 - a0 < mn:
            q[a0:b0] = False
    return q


def kept_text(s, offsets, q):
    """kept tokens -> contiguous character runs of the string s"""
    cm = np.zeros(len(s) + 1, dtype=bool)
    for (a, b), k in zip(offsets, q):
        if k:
            cm[a:b] = True
    cm[1:-1] |= cm[:-2] & cm[2:]                     # bridge the space between two kept tokens
    return [(int(a), int(b)) for a, b in _runs(cm)]


def _fetch(repo, folder):
    """a local copy (repo is a directory holding mmbert-base/ ...) or a Hugging Face download"""
    if os.path.isdir(os.path.join(repo, folder)):
        return os.path.join(repo, folder)
    from huggingface_hub import snapshot_download
    # the root config.json is fetched too: the Hub counts a repo's downloads by it
    return os.path.join(snapshot_download(repo, allow_patterns=[f"{folder}/*", "config.json"]), folder)


def _rank_score(w, h, idx):
    """the ranking head: attention pooling + mean pooling over each passage's token states, then a small MLP"""
    F = torch.nn.functional
    x = torch.stack([torch.cat([torch.softmax(h[i] @ w["att.weight"][0] + w["att.bias"][0], 0) @ h[i], h[i].mean(0)]) for i in idx])
    x = F.layer_norm(x, (x.shape[1],), w["mlp.0.weight"], w["mlp.0.bias"])
    x = F.gelu(F.linear(x, w["mlp.1.weight"], w["mlp.1.bias"]))
    return F.linear(x, w["mlp.3.weight"], w["mlp.3.bias"])[:, 0]


class Chopper:
    """Load with :meth:`from_pretrained`; call :meth:`chop` (list of :class:`Chop`) or :meth:`run` (+ decision)."""

    def __init__(self, tokenizer, encoder, heads, device, threshold=0.5, merge_gap=5, min_run=4, max_length=MAX_LEN,
                 snap="sentence", window_chars=WINDOW_CHARS, context_sentences=0, rank_head=None):
        self.tokenizer, self.encoder, self.device = tokenizer, encoder, device
        self.heads = {k: v.to(device).float() for k, v in heads.items()}
        # since 0.1.13: weights of a trained ranking head (variant "base-pl-rank"), None for all other variants
        self.rank_head = {k: v.to(device).float() for k, v in rank_head.items()} if rank_head else None
        self.threshold, self.merge_gap, self.min_run, self.max_length = threshold, merge_gap, min_run, max_length
        self.sep = f" {tokenizer.sep_token} "
        if snap not in SNAPS:
            raise ValueError(f"snap must be one of {SNAPS}, got {snap!r}")
        self.snap = snap
        # since 0.1.12: also keep this many neighbouring sentences on each side of every chop (0 = off), for sentences that
        # only make sense with the one before/after them (pronouns, conditions, negation). Applied after ``snap``.
        self.context_sentences = int(context_sentences)
        # ranking of long passages (since 0.1.10): a passage longer than window_chars is cut into windows of that size (stride
        # half a window), every window is scored, and each passage's best window is then scored together with the other
        # candidates in ONE read, so the relevances stay comparable (AlloprofReranking NDCG@10 0.571 -> 0.737; the MTEB
        # submission uses exactly this). Chops are unaffected. None = score whole passages (the 0.1.9 behaviour).
        self.window_chars = window_chars

    @classmethod
    def from_pretrained(cls, repo: str = DEFAULT_REPO, variant: str = "base", device: str = "auto",
                        threshold: float | None = None, dtype: torch.dtype | None = None, snap: str = "sentence",
                        window_chars: int | None = WINDOW_CHARS, context_sentences: int = 0) -> "Chopper":
        """repo: HF repo id or a local directory containing ``mmbert-base/`` / ``mmbert-small/``.
        variant: "base" (0.31B, recommended) or "small" (0.14B); for Polish documents "base-pl" (since 0.1.9 the 0.15B chopper on OPI
        PIB's pl-ModernBERT-base, best Polish answers, Polish-only tokenizer), "mmbert-base-pl" (0.31B, the previous Polish default:
        better for mixed-language text), "small-pl" (0.14B) or "base-pl-rank" (since 0.1.13, experimental: "base-pl" trained
        further with a ranking head, for ranking long Polish candidate lists; loaded from wiiiktor/chopper-pl). threshold: p(KEEP) cut-off (default from
        chopper_config.json). dtype: default bfloat16 on CUDA, float32 on CPU. snap: "sentence" (default), "word" or "none".
        window_chars: passages longer than this are ranked by their best window (default 900; None = whole passages).
        context_sentences: also keep this many neighbouring sentences on each side of every chop (default 0 = off)."""
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {list(VARIANTS)}, got {variant!r}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        if repo == DEFAULT_REPO:
            repo = VARIANT_REPO.get(variant, repo)
        d = _fetch(repo, VARIANTS[variant])
        try:
            tok = AutoTokenizer.from_pretrained(f"{d}/encoder")
        except ValueError:                           # transformers 4.x cannot resolve the class name saved by 5.x
            from transformers import PreTrainedTokenizerFast
            cfg = json.load(open(f"{d}/encoder/tokenizer_config.json"))
            sp = {k: cfg[k] for k in ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token") if cfg.get(k)}
            tok = PreTrainedTokenizerFast(tokenizer_file=f"{d}/encoder/tokenizer.json", model_max_length=cfg.get("model_max_length", 8192),
                                          padding_side=cfg.get("padding_side", "right"),
                                          model_input_names=cfg.get("model_input_names", ["input_ids", "attention_mask"]), **sp)
        import transformers
        kw = {"dtype": dtype} if int(transformers.__version__.split(".")[0]) >= 5 else \
            {"torch_dtype": dtype, "reference_compile": False}      # transformers 4.x: old dtype name, no torch.compile (needs triton)
        enc = AutoModel.from_pretrained(f"{d}/encoder", **kw).to(device).eval()
        heads = load_file(f"{d}/heads.safetensors")
        rank_head = load_file(f"{d}/rank_head.safetensors") if os.path.exists(f"{d}/rank_head.safetensors") else None
        dec = json.load(open(f"{d}/chopper_config.json")).get("decode", {})
        thr = dec.get("pred_thr", 0.5) if threshold is None else threshold
        return cls(tok, enc, heads, device, threshold=thr, merge_gap=dec.get("merge_gap", 5),
                   min_run=dec.get("min_run", 4), snap=snap, window_chars=window_chars, context_sentences=context_sentences,
                   rank_head=rank_head)

    # -------------------------------------------------------------- public API
    def chop(self, question: str, passages: list[str]) -> list[Chop]:
        """the chops (exact quotes) of ``passages`` for ``question``, in passage order"""
        return self.run(question, passages).chops

    def run(self, question: str, passages: list[str]) -> ChopResult:
        """chops plus the ANSWER / SEARCH decision"""
        passages = [p if isinstance(p, str) else str(p) for p in passages]
        head = f"Question: {question}"
        segs = self._segments(head, passages)
        chops, p_ans, n = [], 0.0, 0
        rel = [0.0] * len(passages)
        for group in self._groups(head, segs):
            c, pa = self._forward(head, group, passages, rel)
            chops += c; p_ans = max(p_ans, pa); n += 1
        if n == 0:                                                     # no passages: nothing to keep, search
            p_ans = self._forward(head, [], passages, rel)[1]; n = 1
        chops.sort(key=lambda c: (c.passage_index, c.start))
        chops = widen_chops(snap_chops(chops, passages, self.snap), passages, self.context_sentences)
        scores = list(rel)                                             # unrounded: round(x, 4) tied confident models at 0.0
        if self.rank_head is not None:                                 # one short list: the scores of this pass, else rounds
            if sum(len(self._windows(p)) for p in passages) > RANK_POOL or any(len(self._windows(p)) > 1 for p in passages) or n > 1:
                scores = self._rank_rounds(head, passages)
        else:
            best = self._best_window_scores(head, passages)
            if best is not None:
                scores = best
        return ChopResult(chops, "ANSWER" if p_ans >= 0.5 else "SEARCH", p_ans, n, [c.text for c in chops], scores)

    __call__ = run

    def rerank(self, question: str, passages: list[str], top_k: int | None = None,
               tournament: tuple[int, int, int] | None = TOURNAMENT,
               retriever_scores: list[float] | None = None, retriever_mix: float = RETRIEVER_MIX) -> list[tuple[int, float]]:
        """(passage_index, relevance) most relevant first: the chopper as a reranker.

        A relevance is relative to the passages read in the same pass, so since 0.1.11 long candidate lists are ranked
        in rounds (``tournament=(block, keep, reread)``, default (50, 25, 10)): while more than ``block`` candidates
        remain, read them in blocks of ``block`` (in the given order, e.g. the retriever's) and keep the best ``keep`` of
        each; read the survivors together; then, after a block round, read the best ``reread`` of them together once more. A passage's score is
        (rounds survived) + its relevance in the last pass it was in. Up to ``block`` passages this is one plain pass (re-reading a short list hurt StackOverflowDupQuestions);
        HotpotQA-HN (top 100 of a first-stage retriever): NDCG@10 0.835 in one pass vs 0.876 with the default rounds.
        ``tournament=None`` = one plain ranking (the 0.1.10 behaviour, chops come free with :meth:`run`).

        ``retriever_scores`` (since 0.1.13): the first-stage score of every passage, higher = better. The result is then the
        standardised retriever score + ``retriever_mix`` * the standardised chopper rank. Recommended for the variant
        "base-pl-rank" on long candidate lists; the default weight was chosen for that variant.

        Variants with a ranking head always use their own rounds (pools of 24 windows, the best half goes on, the best 10
        are read again); of ``tournament`` they only honour ``None``."""
        if retriever_scores is not None:
            if len(retriever_scores) != len(passages):
                raise ValueError(f"{len(retriever_scores)} retriever_scores for {len(passages)} passages")
            if not len(passages):
                return []
            s = np.zeros(len(passages))
            for i, v in self.rerank(question, passages, None, tournament):
                s[i] = v
            z = lambda x: (x - x.mean()) / (x.std() + 1e-9)            # noqa: E731
            s = z(np.asarray(retriever_scores, dtype=float)) + retriever_mix * z(np.argsort(np.argsort(s)).astype(float))
            r = [(int(i), float(s[i])) for i in np.argsort(-s, kind="stable")]
            return r[:top_k] if top_k else r
        if self.rank_head is not None and tournament:
            s = self._rank_rounds(f"Question: {question}", [p if isinstance(p, str) else str(p) for p in passages], reread=True)
            r = sorted(enumerate(s), key=lambda x: -x[1])
            return r[:top_k] if top_k else r
        if not tournament:
            return self.run(question, passages).ranking(top_k)
        block, keep, reread = tournament
        passages = [p if isinstance(p, str) else str(p) for p in passages]
        head = f"Question: {question}"
        texts = passages
        out = [0.0] * len(texts)

        def read(idx, level):
            sub = [texts[i] for i in idx]
            sc = self._best_window_scores(head, sub) or self._rel(head, sub)   # long passages: best window among these
            for i, v in zip(idx, sc):
                out[i] = level + v
            return dict(zip(idx, sc))

        cur, level = list(range(len(texts))), 0
        while block and len(cur) > block:
            nxt = []
            for b in range(0, len(cur), block):
                sc = read(cur[b:b + block], level)
                nxt += sorted(sc, key=lambda i: -sc[i])[:keep]
            cur, level = sorted(nxt), level + 1
        sc = read(cur, level) if cur else {}
        if reread and level > 0 and len(cur) > reread:
            read(sorted(sorted(sc, key=lambda i: -sc[i])[:reread]), level + 1)
        r = sorted(enumerate(out), key=lambda x: -x[1])
        return r[:top_k] if top_k else r

    # -------------------------------------------------------------- internals
    def _windows(self, text):
        w = self.window_chars
        if not w or len(text) <= w:
            return [text]
        step = w // 2
        return [text[i:i + w] for i in range(0, len(text) - step, step)]

    def _rank_rounds(self, head, passages, reread=False):
        """ranking head: scores of different pools are not comparable, so the best half of every pool meets again until one pool
        is left; with ``reread`` (or after several rounds) its best 10 are read once more. Returns values in [0, 1)."""
        n = len(passages)
        out, txt, cur, level = [0.0] * n, list(passages), list(range(n)), 0
        while cur:
            ws = [(i, w) for i in cur for w in self._windows(txt[i])]
            best = {}
            for b in range(0, len(ws), RANK_POOL):
                block = ws[b:b + RANK_POOL]
                sc = self._rel(head, [w for _, w in block])
                for place, j in enumerate(sorted(range(len(block)), key=lambda j: -sc[j])):
                    key = (-place / len(block), sc[j])                 # between pools: the place in the pool, then the score
                    if block[j][0] not in best or key > best[block[j][0]][0]:
                        best[block[j][0]] = (key, sc[j], block[j][1])
            for i in cur:
                txt[i] = best[i][2]                                    # from now on: the passage's best window
            if len(ws) <= RANK_POOL:
                for i in cur:
                    out[i] = level + best[i][1]
                if len(cur) > 10 and (reread or level):
                    level += 1
                    cur = sorted(sorted(cur, key=lambda i: -out[i])[:10])
                    sc = self._rel(head, [txt[i] for i in cur])
                    for i, v in zip(cur, sc):
                        out[i] = level + v
                break
            o = sorted(cur, key=lambda i: best[i][0], reverse=True)
            for j, i in enumerate(o):
                out[i] = level + 1 - (j + 1) / (len(o) + 1)
            level += 1
            cur = sorted(o[:max(RANK_POOL, len(o) // 2)])
        return [v / (level + 1) for v in out]

    def _rel(self, head, texts):
        """relevance of each text (as in ChopResult.passage_scores, unrounded), from as few reads as fit"""
        rel = [0.0] * len(texts)
        for group in self._groups(head, self._segments(head, texts)):
            self._forward(head, group, texts, rel)
        return list(rel)

    def _best_window_scores(self, head, passages):
        """best-window relevances, or None when no passage is longer than window_chars (or there is nothing to compare)"""
        if len(passages) < 2:
            return None
        windows = [self._windows(p) for p in passages]
        if all(len(w) == 1 for w in windows):
            return None
        flat = self._rel(head, [x for w in windows for x in w])
        best, k = [], 0
        for w in windows:
            part = flat[k:k + len(w)]
            best.append(w[max(range(len(w)), key=part.__getitem__)]); k += len(w)
        return self._rel(head, best)

    def _ntok(self, text):
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _segments(self, head, passages):
        """(passage_index, char offset in the passage, text): stripped passages, too-long ones cut into windows"""
        budget = self.max_length - self._ntok(head) - 2 - _SAFETY       # [CLS]/[SEP] + one separator
        if budget < 16:
            raise ValueError("the question alone fills the 8,192-token input")
        segs = []
        for i, p in enumerate(passages):
            s = p.strip()
            if not s:
                continue
            lead = len(p) - len(p.lstrip())
            e = self.tokenizer(s, add_special_tokens=False, return_offsets_mapping=True)
            off = e["offset_mapping"]
            if len(off) <= budget:
                segs.append((i, lead, s, len(off)))
                continue
            for w in range(0, len(off), budget):                       # one very long passage: token windows
                a, b = off[w][0], off[min(w + budget, len(off)) - 1][1]
                t = s[a:b]
                tl = len(t) - len(t.lstrip())
                if t.strip():
                    segs.append((i, lead + a + tl, t.strip(), min(budget, len(off) - w)))
        return segs

    def _groups(self, head, segs):
        """greedy, in order: as many segments per forward pass as fit into max_length"""
        limit = self.max_length - self._ntok(head) - 2 - _SAFETY
        group, used = [], 0
        for sg in segs:
            cost = sg[3] + 2                                           # the passage + its " [SEP] "
            if group and used + cost > limit:
                yield group; group, used = [], 0
            group.append(sg); used += cost
        if group:
            yield group

    @torch.no_grad()
    def _forward(self, head, group, passages, rel=None):
        s, spans = head, []
        for (i, off, text, _) in group:
            s += self.sep
            spans.append((len(s), len(s) + len(text), i, off))
            s += text
        e = self.tokenizer(s, return_offsets_mapping=True, truncation=True, max_length=self.max_length,
                           return_tensors="pt")
        if len(group) > 1 and e["input_ids"].shape[1] >= self.max_length:  # estimate was off: split the group
            m = len(group) // 2
            c1, p1 = self._forward(head, group[:m], passages, rel)
            c2, p2 = self._forward(head, group[m:], passages, rel)
            return c1 + c2, max(p1, p2)
        off = e.pop("offset_mapping")[0].tolist()
        # the ranking-head variant was trained and tested under autocast; the others in plain bf16 (their published numbers)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.rank_head is not None and str(self.device).startswith("cuda")):
            h = self.encoder(**{k: v.to(self.device) for k, v in e.items()}).last_hidden_state[0]
        h = h.float()
        p = torch.sigmoid(h @ self.heads["keep.weight"].T + self.heads["keep.bias"])[:, 0].cpu().numpy()
        p_ans = float(torch.softmax(h[0] @ self.heads["decision.weight"].T + self.heads["decision.bias"], -1)[1])
        body = np.array([a >= len(head) and b > a for a, b in off])
        if rel is not None and spans:                                  # passage relevance: mean of its top tokens' p(KEEP)
            st = np.array([a for a, _ in off]); en = np.array([b for _, b in off])
            if self.rank_head is not None:
                ix = [np.where((st >= sa - 1) & (en <= sb) & (en > st))[0] for (sa, sb, _, _) in spans]
                ok = [k for k, x in enumerate(ix) if len(x)]
                if ok:
                    r = _rank_score(self.rank_head, h, [torch.as_tensor(ix[k], device=h.device) for k in ok]).cpu().numpy()
                    for k, v in zip(ok, r):
                        m = float(np.clip(np.sort(p[ix[k]])[-TOP_K_TOKENS:].mean(), 1e-5, 1 - 1e-5))
                        v = float(v) + RANK_CHOP_WEIGHT * float(np.log(m / (1 - m)))
                        i = spans[k][2]
                        rel[i] = max(rel[i], float(1 / (1 + np.exp(-v / 4))))     # monotone squashing to 0..1
            for (sa, sb, i, _) in spans if self.rank_head is None else ():
                v = p[(st >= sa) & (en <= sb) & (en > st)]
                if len(v):
                    rel[i] = max(rel[i], float(np.sort(v)[-TOP_K_TOKENS:].mean()))
        q = shape((p > self.threshold) & body, self.merge_gap, self.min_run) & body
        out = []
        for a, b in kept_text(s, off, q):
            for (sa, sb, i, poff) in spans:                            # a run may cross a separator: cut per passage
                x, y = max(a, sa), min(b, sb)
                if y <= x:
                    continue
                t = s[x:y]
                x += len(t) - len(t.lstrip()); y -= len(t) - len(t.rstrip())
                if y - x <= 2:
                    continue
                ts = [k for k, (u, v) in enumerate(off) if q[k] and u < y and v > x]
                start, end = poff + (x - sa), poff + (y - sa)
                out.append(Chop(i, start, end, passages[i][start:end], float(p[ts].mean()) if ts else None))
        return out, p_ans
