"""Round-2 rows for the Instella chopper (user 2026-12-21: "if decision is Search, snippets should be given again, with the previously missing chop,
and model should now be trained to chop again, but without chops previously chosen"; "should be all missing facts").
Round 1: the rank-128 slice (run7) chops the passages of a decide row that lost one step (or every passage with a chop). Round 2: the same question,
the search question and the round-1 chops ("Already found") go in front of ALL the original passages (the missing one back in place); the target is
every gold span NOT already covered by the round-1 chops. Sentences already found are "don't keep" examples.
The extra context rides in the question field, so the trainers need no change: head = "Question: <q>\n\nSearching for: <sq>\n\nAlready found:\n- ...\n\nPassages:\n".
Out: <out>/train.jsonl (round-2 rows + as many round-1 rows, shuffled), <out>/hs.jsonl (the usual 400 round-1 test rows),
     <out>/hs2.jsonl (round-2 test rows from decide/hs.jsonl, 5th field = round-1 chop spans, to measure re-kept old chops).
env DATA/DEC (sub-dirs of <instella dir>, default data / decide), R1=0 = round-2 rows only.
usage: mk_round2.py <model dir> <idxall.pt> <run7 slice.pt> <instella dir> <out dir> [max train rows]"""
import sys, os, json, random
MOD, IDX, SL, I, OUT = sys.argv[1:6]; NMAX = int(sys.argv[6]) if len(sys.argv) > 6 else 10 ** 9
os.makedirs(OUT, exist_ok=True)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "self_chop.py")).read(); src = src[:src.index('VA, TR = load("hs")')]
sys.argv = ["x", MOD, "-", OUT, "--idx", IDX, "--heads", "16", "--neurons", "99999", "--r", "128"]; exec(src)
hp, np_ = torch.load(IDX, map_location="cpu")["idx"]; S = Slice(hp, np_, 128).to(dev); S.load_state_dict(torch.load(SL, map_location=dev)["sd"]); S.requires_grad_(False); S.merge()
torch.set_grad_enabled(False)
def c1(q, ps):
    """round-1 chops of ps -> per passage list of (a, b) char ranges in the ORIGINAL passage text, and the "- ..." lines"""
    head = [bos] + tk.encode(f"Question: {q}\n\nPassages:\n", add_special_tokens=False); s = ""; st = []
    for k, x in enumerate(ps): s += ("\n\n" if k else "") + f"[{k+1}] "; st.append(len(s) - (len(x) - len(x.lstrip()))); s += x.strip()
    e = tk(s, add_special_tokens=False, return_offsets_mapping=True); ids = e["input_ids"][:6000]; of = e["offset_mapping"][:6000]
    x_ = torch.tensor([head + ids + END], device=dev); pk = shape((torch.sigmoid(S(x_, len(head), len(head) + len(ids))) > .5).cpu().numpy()); c = np.zeros(len(s) + 1, bool)
    for j, v in enumerate(pk):
        if v: c[(pk[j - 1] and of[j - 1][1]) if j and pk[j - 1] else of[j][0]:max(of[j][1], of[j][0] + 1)] = True
    rng, lines = [], []
    for x, z in zip(ps, st):
        lead = len(x) - len(x.lstrip()); m = c[z + lead:z + len(x)]; d = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0])).reshape(-1, 2)
        r = [(int(a) + lead, int(b) + lead) for a, b in d if x[a + lead:b + lead].strip()]; rng.append(r)
        if r: lines.append("- " + " ".join(x[a:b].replace("\n", " ").strip() for a, b in r))
    return rng, lines
def round2(q, ops, osp, dps, ds, tg):
    """dps = the passages round 1 saw (a subset of ops, same order) -> round-2 row + round-1 spans in ops coordinates"""
    pos = []; j = 0
    for i, p in enumerate(ops):
        if j < len(dps) and p == dps[j]: pos.append(i); j += 1
    if j != len(dps): return None
    rng, lines = c1(q, dps); old = [[pos[k], a, b] for k, r in enumerate(rng) for a, b in r]; cov = {}
    for i, a, b in old: cov.setdefault(i, []).append((a, b))
    new = []
    for i, a, b in osp:                                                               # gold minus what round 1 already chopped
        cut = sorted(cov.get(i, [])); x = a
        for ca, cb in cut:
            if cb <= x or ca >= b: continue
            if ca > x: new.append([i, x, ca])
            x = max(x, cb)
        if x < b: new.append([i, x, b])
    new = [s_ for s_ in new if ops[s_[0]][s_[1]:s_[2]].strip()]
    q2 = f"{q.strip()}\n\nSearching for: {tg.split(':', 1)[1].strip()}\n\nAlready found:\n" + ("\n".join(lines) if lines else "(nothing)")
    return [q2, ops, new, ds + "_r2"], old
L = lambda f: [json.loads(l) for l in open(f)]
log("round-1 chops of the test rows")
OH = L(f"{I}/data/hs.jsonl"); DH = L(f"{I}/decide/hs.jsonl"); h2 = []; oi = -1
for r in DH:
    if r[4] == "answer": oi += 1; continue
    o = OH[oi]; x = round2(o[0], o[1], o[2], r[1], o[3], r[4])
    if x: h2.append(x[0] + [x[1]])
open(f"{OUT}/hs2.jsonl", "w").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in h2)
open(f"{OUT}/hs.jsonl", "w").writelines(json.dumps(x[:4], ensure_ascii=False) + "\n" for x in OH)
log(f"test: {len(h2)} round-2 rows | spans left per row {np.mean([len(x[2]) for x in h2]):.2f} | rows with nothing left {sum(not x[2] for x in h2)}")
OT = L(f"{I}/{os.environ.get('DATA', 'data')}/train.jsonl"); DT = L(f"{I}/{os.environ.get('DEC', 'decide')}/train.jsonl"); t2 = []; t0 = time.time()
cand = [k for k, r in enumerate(DT) if r[4] != "answer" and len(r[1]) < len(OT[k][1])][:NMAX]
for n, k in enumerate(cand):
    o, r = OT[k], DT[k]; x = round2(o[0], o[1], o[2], r[1], o[3], r[4])
    if x: t2.append(x[0])
    if n % 500 == 0: log(f"train {n}/{len(cand)} | {(time.time()-t0)/(n+1):.2f} s a row")
used = set(cand); rg = random.Random(5); r1 = [] if os.environ.get("R1") == "0" else [OT[k] for k in rg.sample([k for k in range(len(OT)) if k not in used], len(t2))]
mix = t2 + r1; rg.shuffle(mix)
open(f"{OUT}/train.jsonl", "w").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in mix)
log(f"ROUND2 DONE train {len(mix)} rows = {len(t2)} round-2 + {len(r1)} round-1 | round-2 rows with nothing left {sum(not x[2] for x in t2)} | spans left {np.mean([len(x[2]) for x in t2]):.2f}")
for x in t2[:2]: log("ex: " + x[0][:600].replace("\n", " / ") + " || keep: " + " | ".join(x[1][i][a:b][:120] for i, a, b in x[2][:3]))
