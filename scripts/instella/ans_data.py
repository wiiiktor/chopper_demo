"""Rows for ans_test.py: the 400 hop-study questions (MuSiQue dev, 100 per hop count). 20 passages = MuSiQue's own pool; 48 = the same + 28 passages of other
questions, shuffled. Gold answers stay at home (judge). Shots come from TRAINING rows, two with whole passages and two in chop style, the same for every arm."""
import json, random
H = "/media/wii/bigdata/hopstudy"; rd = lambda f: [json.loads(l) for l in open(f)]
C = rd(f"{H}/ctx_hs.jsonl"); N = {a: {x["q"]["qid"]: x["messages"][0]["content"][7:].rsplit("\n\nQuestion:", 1)[0] for x in rd(f"{H}/st_{a}.jsonl")} for a in ("small", "perfect")}
pool = [p["text"] for c in C for p in c["passages"]]; R = []
for c in C:
    rg = random.Random(c["row"]); P = [p["text"] for p in c["passages"]]; T = {p.split("\n")[0] for p in P}; more = []
    while len(more) < 28:
        x = rg.choice(pool); t = x.split("\n")[0]
        if t not in T: T.add(t); more.append(x)
    L = P + more; rg.shuffle(L); R.append({"row": c["row"], "hops": int(c["dataset"][3]), "q": c["question"], "p20": P, "p48": L, "small": N["small"][c["row"]], "perfect": N["perfect"][c["row"]]})
CT = {(c["dataset"], c["row"]): c for c in rd("/media/wii/bigdata/rr/pack/ctx_mhtrain2.jsonl")}; Q = rd("/media/wii/bigdata/rr/pack/qw_mhtrain2.jsonl"); rg = random.Random(3); rg.shuffle(Q); S = []
test = {c["question"].strip().lower() for c in C}
for q in Q:
    c = CT[(q["dataset"], q["row"])]; g = sorted({s[0] for s in q["spans"]})
    if not (2 <= len(g) <= 3) or len(c["answer"].split()) > 4 or c["question"].strip().lower() in test: continue
    tx = [c["passages"][k]["text"] for k in g]
    if max(map(len, tx)) > 600 or not any(c["answer"].lower() in t.lower() for t in tx): continue
    if len(S) % 2 == 0: n = "\n\n".join(tx)
    else: n = "\n".join("- " + " ".join(c["passages"][k]["text"][a:b].replace("\n", " ") for kk, a, b in sorted(q["spans"]) if kk == k) for k in g)
    S.append([n, c["question"], c["answer"]])
    if len(S) == 4: break
json.dump({"rows": R, "shots": S}, open("/media/wii/bigdata/instella/ansdata.json", "w"), ensure_ascii=False); print(len(R), sum(len(r["p48"]) for r in R) / len(R)); print(json.dumps(S, indent=1, ensure_ascii=False))
