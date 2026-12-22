"""200k+ chop rows for the Instella LoRA run (user 2026-12-20: "ok to 200k"): the 102,654 rows of the universal chopper + every NEW question from the other English/mixed sets.
Dropped: questions of the 400 test rows, rows whose quoted passage is a gold passage of a test question, exact repeats (same question AND same passages).
usage: mkdata200.py <cm_v1 rows to keep>"""
import collections, hashlib, json, os, random, re, sys
P = "/media/wii/bigdata/rr/pack"; O = "/media/wii/bigdata/instella/data200"; os.makedirs(O, exist_ok=True); nq = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
HS = [json.loads(l) for l in open("/media/wii/bigdata/hopstudy/ctx_hs.jsonl")]; TQ = {nq(c["question"]) for c in HS}; GP = {nq(c["passages"][g]["text"]) for c in HS for gs in c["groups"] for g in gs}
BASE = "cm8k,rrfull20,rrfull20b,mqu,mhtrain2,mhret,hpq,w2,qasper,msc".split(","); NEW = "cm_v1,rrfull,u_train2,u_train3,u_wtrain,lab,nqen".split(",")
seenq, seen, out, rep = set(), set(), [], {}
for n in BASE + NEW:
    Q = {(d["dataset"], d["row"]): d["spans"] for d in map(json.loads, open(f"{P}/qw_{n}.jsonl"))}; r = collections.Counter(); mine = []; qs = set()
    for c in map(json.loads, open(f"{P}/ctx_{n}.jsonl")):
        sp = Q.get((c["dataset"], c["row"])); q = nq(c["question"]); ps = [x["text"] for x in c["passages"]]
        if sp is None: r["no label"] += 1; continue
        if q in TQ: r["test question"] += 1; continue
        if any(nq(ps[s[0]]) in GP for s in sp): r["test passage"] += 1; continue
        if n in NEW and q in seenq: r["old question"] += 1; continue
        h = hashlib.md5((q + "|" + "|".join(ps)).encode()).digest()
        if h in seen: r["repeat"] += 1; continue
        if any(not (0 <= a < b <= len(ps[i])) for i, a, b in sp): r["bad span"] += 1; continue
        seen.add(h); qs.add(q); mine.append((c["question"], ps, sp, c["dataset"]))
    if n == "cm_v1": random.Random(0).shuffle(mine); mine = mine[:int(sys.argv[1])]
    seenq |= qs; out += mine; print(f"{n:10s} kept {len(mine):6d} | dropped {dict(r)}", flush=True)
random.Random(0).shuffle(out); open(f"{O}/train.jsonl", "w").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
os.system(f"cp /media/wii/bigdata/instella/data/hs.jsonl {O}/hs.jsonl"); print(len(out), "rows | no chops", sum(not x[2] for x in out), "| mean chars", sum(sum(map(len, x[1])) for x in out) // len(out), collections.Counter(x[3] for x in out).most_common(12))
# how much did the 60k run share with the test?
old = [json.loads(l) for l in open("/media/wii/bigdata/instella/data/train.jsonl")]; U = {nq(x[1][s[0]]) for x in old for s in x[2]}
json.dump([c["row"] for c in HS if any(nq(c["passages"][g]["text"]) in U for gs in c["groups"] for g in gs)], open(f"{O}/hs_shared_with_60k.json", "w"))
