"""Answer-or-search rows for the Instella chopper (user 2026-12-21: "decision Search makes sense even if there are 5 facts, but fact 6 is missing;
make this dataset with removed facts and even writing questions to get these facts; use this for training experts").
Every row of the 60k set (run3) gets a target written after the passages:  "answer"  or  "search: <one question for the first missing fact>".
- MuSiQue rows (hop2-4, musique) with every hop present: half lose the passages of one random hop k (sometimes also the later hops);
  target = the natural question of hop k, with the answers of the earlier hops filled in (MuSiQue decomposition, as scripts/tool/tool_build.py).
- MuSiQue rows whose answer is not in the passages (mqu): target = the question of the first hop whose gold paragraph is absent.
- single-fact rows (hop1, NQ, TriviaQA, one-step Wikipedia, web questions, HotpotQA, 2Wiki): 15% lose every passage with a chop -> "search: <the question>".
- rows with no chops: conversations (cm, msc) -> "answer" (nothing from memory is needed); all others -> "search: <the question>".
Removed passages take their chops with them. Rows are converted, not added: still 60,000 rows, none repeated.
Test (from hs.jsonl, the 400 test questions): each question twice, complete ("answer") and with one fact removed ("search: ...") = 800 rows.
usage: [SRC=<data dir>] mk_decide.py <out dir>   (SRC default instella/data = the 60k set; instella/data200 for the full run)"""
import collections, json, os, random, re, sys
O = sys.argv[1]; os.makedirs(O, exist_ok=True); R = random.Random(11); RR = "/media/wii/bigdata/rr"; P = f"{RR}/pack"
TRIP = json.load(open(f"{RR}/tool_triples.json")); NATQ = json.load(open(f"{RR}/tool_natq.json"))
RAW = {}
for f in ("train", "dev"):
    for l in open(f"/media/wii/bigdata/musique_raw/musique_ans_v1.0_{f}.jsonl"):
        r = json.loads(l); RAW[r["question"].strip()] = r
def hop_questions(r):
    out, ans = [], []
    for h in r["question_decomposition"]:
        q = h["question"]
        if ">>" in q:
            w = TRIP.get(q)
            if not w or any(f"#{j}" in q and f"#{j}" not in w for j in range(1, 6)): w = "What is the {1} of {0}?".format(*[x.strip() for x in q.split(">>", 1)])
            q = w
        for j, a in enumerate(ans): q = q.replace(f"#{j + 1}", a)
        out.append(" ".join(NATQ.get(q, q).split())); ans.append(h["answer"])
    return out
key = lambda q, ps: (q.strip(), ps[0][:120] if ps else "")
GR = {}
for f in ("mhtrain2", "mhret", "mqu", "rrfull20", "rrfull20b", "hs"):
    for c in map(json.loads, open(f"{P}/ctx_{f}.jsonl")):
        GR[key(c["question"], [p["text"] for p in c["passages"]])] = c["groups"]
nt = lambda s: " ".join(s.split()).lower()
def drop(ps, sp, gone):
    keep = [i for i in range(len(ps)) if i not in gone]; new = {o: i for i, o in enumerate(keep)}
    return [ps[i] for i in keep], [[new[i], a, b] for i, a, b in sp if i in new]
MULTI = {"hop2", "hop3", "hop4", "musique"}; CONV = {"cm", "msc"}
def convert(q, ps, sp, ds, rate, st):
    raw = RAW.get(q.strip())
    if ds == "mqu":
        t = "search: " + q.strip()
        if raw:
            hq = hop_questions(raw); text = " ".join(nt(p) for p in ps)
            for g, h in enumerate(raw["question_decomposition"]):
                gp = raw["paragraphs"][h["paragraph_support_idx"]]["paragraph_text"]
                if nt(gp)[:150] not in text: t = "search: " + hq[g]; break
        st["mqu"] += 1; return q, ps, sp, t
    if not sp:
        st["empty"] += 1; return q, ps, sp, ("answer" if ds in CONV else "search: " + q.strip())
    gr = GR.get(key(q, ps)) if ds in MULTI else None
    if gr and raw and len(gr) == len(raw["question_decomposition"]) and all(len(g) for g in gr) and R.random() < min(1, rate * 1.6):
        H = len(gr); k = R.randrange(H); hops = [k] + ([g for g in range(k + 1, H)] if R.random() < .3 else [])
        gone = {i for g in hops for i in gr[g]}
        if not any(i in gone for g in range(H) if g not in hops for i in gr[g]):
            ps2, sp2 = drop(ps, sp, gone); st[f"cut hop {k+1} of {H}"] += 1; return q, ps2, sp2, "search: " + hop_questions(raw)[k]
    if ds not in MULTI and ds not in CONV and ds not in ("qasper", "lab") and R.random() < rate * .3:
        gone = {i for i, _, _ in sp}
        if len(gone) < len(ps):
            ps2, sp2 = drop(ps, sp, gone); st["single removed"] += 1; return q, ps2, sp2, "search: " + q.strip()
    st["answer"] += 1; return q, ps, sp, "answer"
st = collections.Counter(); R.seed(11); out = []
for l in open(os.environ.get("SRC", "/media/wii/bigdata/instella/data") + "/train.jsonl"):
    q, ps, sp, ds = json.loads(l); q2, ps2, sp2, t = convert(q, ps, sp, ds, .5, st); out.append([q2, ps2, sp2, ds, t])
open(f"{O}/train.jsonl", "w").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
print("train", len(out), dict(st), "| search share", round(sum(x[4] != "answer" for x in out) / len(out), 3))
ht = collections.Counter(); hs = []
for l in open("/media/wii/bigdata/instella/data/hs.jsonl"):
    q, ps, sp, ds = json.loads(l)[:4]; hs.append([q, ps, sp, ds, "answer"])
    for _ in range(50):
        r = convert(q, ps, sp, ds, 1.0, collections.Counter())
        if r[3] != "answer": hs.append([*r[:3], ds, r[3]]); ht[ds] += 1; break
open(f"{O}/hs.jsonl", "w").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in hs)
print("test", len(hs), "search rows per kind", dict(ht))
ex = [x for x in out if x[4].startswith("search") and x[3] in MULTI]
for x in ex[:6]: print(" ex:", x[0], "->", x[4], "|", len(x[1]), "passages")
