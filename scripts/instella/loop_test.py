"""The full chop -> answer-or-search -> chop again loop with plain Instella as the answerer (no answerer add-on; user 2026-12-22:
"yes, run test on rented gpu"). Same 400 hop-study questions as ans_test.py, the 20-passage pools only.
The answerer is the BASE model with fixed few-shot examples: after "Next:" it writes either "ANSWER: <short answer>" or
"SEARCH: <question for the missing fact>". A search runs round 2 of the slice over the same 20 passages (the training setup:
question + "Searching for" + "Already found" in the question field), the new chops join the notes, and the answerer goes again.
At most MAXS searches; after the last one the answerer must answer (answer-only prompt, the one ans_test.py uses).
Arms:  one    = round-1 chops, answer-only prompt (the ans_test.py baseline, "chopst20")
       loop   = round-1 chops, then the loop
       pfull  = gold sentences of every hop, loop prompt (should ANSWER at once)
       pdrop  = gold sentences minus one hop (should SEARCH), then the loop with round 2 over the 20 passages
Gold answers stay at home: the judge runs locally afterwards (loop_judge.py).
usage: R=128 loop_test.py <model> <ansdata.json> <slice.pt> <idx.pt> <out dir> [n rows]"""
import sys, time, json, os, types, random
MOD, DATA, SL, IDX, OUT = sys.argv[1:6]; NR = int(sys.argv[6]) if len(sys.argv) > 6 else 400; MAXS = int(os.environ.get("MAXS", "2"))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "self_chop.py")).read(); src = src[:src.index('VA, TR = load("hs")')]
sys.argv = ["x", MOD, "-", OUT, "--idx", IDX, "--heads", "16", "--neurons", "99999", "--r", os.environ.get("R", "128")]; exec(src)
from transformers import DynamicCache
hp, np_ = torch.load(IDX, map_location="cpu")["idx"]; S = Slice(hp, np_, A.r).to(dev); S.load_state_dict(torch.load(SL, map_location=dev)["sd"]); S.requires_grad_(False)
S.merge(); S.lora.to(bf)
ANSW = os.environ.get("ANSW", "")                       # answerer add-on (ans_train.py): decides with zero-shot prompt, LoRA on
if ANSW:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import alora; AM = alora.add(M, int(os.environ.get("AR", "16")), dev); alora.load(AM, torch.load(ANSW)); alora.set_on(False)
M.to(dev); torch.set_grad_enabled(False)
THR = [2000]
for m in MO:
    m.st = [torch.stack([getattr(e, k).weight.data for e in m.experts]) for k in ("gate_proj", "up_proj", "down_proj")]
    for k, t in zip(("gate_proj", "up_proj", "down_proj"), m.st):
        for j, e in enumerate(m.experts): getattr(e, k).weight.data = t[j]
    torch.cuda.empty_cache()
def moe2(self, h, ix, w):
    n, k = ix.shape; e = ix.reshape(-1); o = e.argsort(stable=True); es = e[o]; c = torch.bincount(e, minlength=64); cl = c.tolist(); mx = max(cl)
    if 64 * mx > THR[0]: return moe(self, h, ix, w)
    tok = torch.arange(n, device=h.device).repeat_interleave(k)[o]; pos = torch.arange(n * k, device=h.device) - (c.cumsum(0) - c)[es]
    X = h.new_zeros(64, mx, h.shape[1]); X[es, pos] = h[tok]; g, u, d = self.st
    Y = torch.bmm(F.silu(torch.bmm(X, g.transpose(1, 2))) * torch.bmm(X, u.transpose(1, 2)), d.transpose(1, 2))
    return torch.zeros_like(h).index_add_(0, tok, Y[es, pos] * w.reshape(-1)[o].to(h.dtype)[:, None])
for m in MO: m.moe = types.MethodType(moe2, m)
D_ = json.load(open(DATA)); RW = D_["rows"]; RW = [RW[i] for i in range(0, 400, max(1, 400 // NR))][:NR]
T = lambda s: tk.encode(s, add_special_tokens=False)
NL_ = {i for i in range(len(tk)) if "\n" in tk.decode([i])}
# ---- two cached prefixes: answer-only (as ans_test.py) and answer-or-search
pa = lambda n, q: f"Notes:\n{n}\n\nQuestion: {q}\nAnswer:"
pd = lambda n, q: f"Notes:\n{n}\n\nQuestion: {q}\nNext:"
SH = D_["shots"]
def drop(n, k):                                           # a shot's notes without its k-th passage (two notes formats in the shots)
    if n.startswith("- "): L = n.split("\n"); return "\n".join(L[:k] + L[k + 1:])
    L = n.split("\n\n"); return "\n\n".join(L[:k] + L[k + 1:])
DSH = [(SH[0][0], SH[0][1], "ANSWER: " + SH[0][2]),
       (drop(SH[2][0], 1), SH[2][1], "SEARCH: What language is Avedik published in?"),
       (SH[1][0], SH[1][1], "ANSWER: " + SH[1][2]),
       (drop(SH[3][0], 2), SH[3][1], "SEARCH: When does the school year start in Sweden?"),
       (SH[2][0], SH[2][1], "ANSWER: " + SH[2][2]),
       (drop(SH[0][0], 1), SH[0][1], "SEARCH: When does the academic year start in Malaysia?"),
       (SH[3][0], SH[3][1], "ANSWER: " + SH[3][2])]
PREA = [bos] + T("Answer each question from its notes with a short answer.\n\n" + "".join(f"{pa(n, q)} {a}\n\n" for n, q, a in SH))
PRED = [bos] + T("Answer each question from its notes with a short answer. If the notes miss a fact that the answer needs, "
                 "write a search for that one fact instead.\n\n" + "".join(f"{pd(n, q)} {a}\n\n" for n, q, a in DSH))
CA, CD = DynamicCache(), DynamicCache()
B(input_ids=torch.tensor([PREA], device=dev), past_key_values=CA, use_cache=True); B(input_ids=torch.tensor([PRED], device=dev), past_key_values=CD, use_cache=True)
def gen(cache, pre, prompt, mx=40):
    THR[0] = 2000; cache.crop(len(pre)); x = torch.tensor([T(prompt)], device=dev); L = x.shape[1]; out = []
    for _ in range(mx):
        t = int(M.lm_head(B(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]).argmax())
        if t in NL_ or t == C.eos_token_id: break
        out.append(t); x = torch.tensor([[t]], device=dev)
    return tk.decode(out).strip(), L
def gen0(prompt, mx=40):
    """no cached prefix (answerer add-on, zero-shot): bos + prompt"""
    THR[0] = 2000; cache = DynamicCache(); x = torch.tensor([[bos] + T(prompt)], device=dev); L = x.shape[1]; out = []
    for _ in range(mx):
        t = int(M.lm_head(B(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]).argmax())
        if t in NL_ or t == C.eos_token_id: break
        out.append(t); x = torch.tensor([[t]], device=dev)
    return tk.decode(out).strip(), L
def decide(n, q):
    if ANSW:
        alora.set_on(True); s, L = gen0(pd(n or "(nothing)", q)); alora.set_on(False)
    else: s, L = gen(CD, PRED, pd(n or "(nothing)", q))
    if s.upper().startswith("SEARCH:"): return "SEARCH", s[7:].strip(), L
    return "ANSWER", (s[7:].strip() if s.upper().startswith("ANSWER:") else s), L
def enc2(q, ps):
    head = [bos] + T(f"Question: {q}\n\nPassages:\n"); s = ""; st = []
    for k, x in enumerate(ps): s += ("\n\n" if k else "") + f"[{k+1}] "; st.append(len(s)); s += x.strip()
    e = tk(s, add_special_tokens=False, return_offsets_mapping=True); return head + e["input_ids"] + END, len(head), len(head) + len(e["input_ids"]), e["offset_mapping"], s, st
def chop(q, ps):
    """-> lines without titles (for "Already found", as in training), lines with titles (answerer notes), kept fraction"""
    THR[0] = 8000; ids, a, b, of, s, st = enc2(q, ps); pk = shape((torch.sigmoid(S(torch.tensor([ids], device=dev), a, b)) > .5).cpu().numpy()); c = np.zeros(len(s) + 1, bool)
    for j, v in enumerate(pk):
        if v: c[(pk[j - 1] and of[j - 1][1]) if j and pk[j - 1] else of[j][0]:max(of[j][1], of[j][0] + 1)] = True
    o1, o2, kept = [], [], 0
    for x, z in zip(ps, st):
        x = x.strip(); d = np.flatnonzero(np.diff(np.r_[0, c[z:z + len(x)].astype(np.int8), 0])).reshape(-1, 2); r = [x[i:j].replace("\n", " ").strip() for i, j in d]; r = [y for y in r if y]
        if not r: continue
        kept += sum(map(len, r)); t = x.split("\n")[0].strip(); y = " ".join(r); o1.append("- " + y); o2.append("- " + (y if y.startswith(t) else f"{t}: {y}"))
    return o1, o2, kept / max(1, sum(len(p.strip()) for p in ps))
def loop(q, ps, f1, f2):
    """f1/f2 = notes so far (Already-found lines / answerer lines) -> final answer, trace"""
    tr = []; ptok = 0
    for k in range(MAXS + 1):
        if k == MAXS: p, L = gen(CA, PREA, pa("\n".join(f2) or "(no notes)", q)); tr.append(["FORCED", p]); return p, tr, ptok + L
        d, s, L = decide("\n".join(f2), q); ptok += L
        if d == "ANSWER":
            if ANSW: s, L = gen(CA, PREA, pa("\n".join(f2) or "(no notes)", q)); ptok += L            # the add-on only decides; plain Instella answers
            tr.append(["ANSWER", s]); return s, tr, ptok
        q2 = f"{q.strip()}\n\nSearching for: {s}\n\nAlready found:\n" + ("\n".join(f1) if f1 else "(nothing)")
        n1, n2, _ = chop(q2, ps); new = [i for i, x in enumerate(n1) if x not in f1]
        tr.append(["SEARCH", s, len(new)]); f1 = f1 + [n1[i] for i in new]; f2 = f2 + [n2[i] for i in new]
nt = lambda x: "- " + x[2:].split(": ", 1)[-1]                       # "- Title: text" -> "- text" (Already-found style)
G = open(f"{OUT}/answers.jsonl", "w"); t0 = time.time()
for i, r in enumerate(RW):
    q, ps = r["q"], r["p20"]; c1, c2, kp = chop(q, ps)
    rec = lambda arm, p, tr, L: G.write(json.dumps({"arm": arm, "row": r["row"], "hops": r["hops"], "pred": p, "trace": tr, "ptok": L, "kept20": kp}, ensure_ascii=False) + "\n")
    p, L = gen(CA, PREA, pa("\n".join(c2) or "(no notes)", q)); rec("one", p, [], L)
    p, tr, L = loop(q, ps, c1, c2); rec("loop", p, tr, L)
    pf = [x for x in r["perfect"].split("\n") if x.strip()]; p, tr, L = loop(q, ps, [nt(x) for x in pf], pf); rec("pfull", p, tr, L)
    k = random.Random(r["row"]).randrange(len(pf)); pr_ = pf[:k] + pf[k + 1:]
    p, tr, L = loop(q, ps, [nt(x) for x in pr_], pr_); tr.insert(0, ["DROPPED", pf[k][:200]]); rec("pdrop", p, tr, L)
    G.flush()
    if i in (4, 19) or (i + 1) % 50 == 0: log(f"{i+1}/{len(RW)} rows, {(time.time()-t0)/(i+1):.2f} s a row | peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")
log("LOOP DONE")
