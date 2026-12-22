"""Answerer rows (user 2026-12-22: "yes, run the test" after plain Instella could not steer the loop): the answerer reads the question and the
notes (chops) and writes "ANSWER" or "SEARCH: <one question for the missing fact>". The answer itself is written afterwards by plain Instella
(answer-only prompt), so no gold answers are needed here. Source = decide200 (mk_decide.py): passages of a removed fact are already gone, so the
notes = the gold spans still present. Imperfect chops are imitated: 40% of rows get 1-2 extra sentences from non-gold passages.
Conversations (cm, msc: "answer" with empty notes) are left out. Test = decide200/hs.jsonl (400 questions, complete + one fact removed), no extras.
usage: mk_answerer.py <decide dir> <out dir> [keep fraction]"""
import json, random, re, sys, os
DEC, OUT = sys.argv[1:3]; FR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2; os.makedirs(OUT, exist_ok=True); R = random.Random(5)
def title(p):
    t = p.strip().split("\n")[0].strip(); return t if len(t) <= 120 and "\n" in p.strip() else ""
def notes(ps, sp, extra):
    by = {}
    for i, a, b in sorted(sp): by.setdefault(i, []).append(ps[i][a:b].replace("\n", " ").strip())
    L = []
    for i, v in sorted(by.items()):
        y = " ".join(x for x in v if x); t = title(ps[i])
        if y: L.append("- " + (y if not t or y.startswith(t) else f"{t}: {y}"))
    if extra:
        other = [i for i in range(len(ps)) if i not in by]
        for i in R.sample(other, min(len(other), R.choice((1, 2)))):
            body = ps[i].strip().split("\n", 1)[-1]; ss = [s for s in re.split(r"(?<=[.!?])\s+", body) if 30 < len(s) < 400]
            if ss: t = title(ps[i]); s = R.choice(ss); L.insert(R.randrange(len(L) + 1), "- " + (f"{t}: {s}" if t else s))
    return "\n".join(L)
def row(r, extra):
    q, ps, sp, ds, tg = r[:5]
    if ds in ("cm", "msc"): return None
    if tg.startswith("search"): t = " SEARCH: " + tg.split(":", 1)[1].strip()
    else:
        if not sp: return None
        t = " ANSWER"
    return {"p": f"Notes:\n{notes(ps, sp, extra) or '(nothing)'}\n\nQuestion: {q.strip()}\nNext:", "t": t, "ds": ds}
n = {"answer": 0, "search": 0}
with open(f"{OUT}/train.jsonl", "w") as G:
    for l in open(f"{DEC}/train.jsonl"):
        if R.random() > FR: continue
        x = row(json.loads(l), R.random() < .4)
        if x: G.write(json.dumps(x, ensure_ascii=False) + "\n"); n["search" if "SEARCH" in x["t"] else "answer"] += 1
with open(f"{OUT}/test.jsonl", "w") as G:
    for l in open(f"{DEC}/hs.jsonl"):
        x = row(json.loads(l), False)
        if x: G.write(json.dumps(x, ensure_ascii=False) + "\n")
print(n)
