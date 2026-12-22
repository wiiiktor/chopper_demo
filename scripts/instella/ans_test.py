"""Does Instella answer as well from the slice's chops as from the full text, and how much time does it save? (user 2026-12-20: "yes, test instella")
One NVIDIA card, one question at a time. Base model, 4 fixed shots (cached prefix), greedy, the answer ends at a newline.
usage: ans_test.py <model> <ansdata.json> <slice.pt> <idx.pt> <out dir> [n rows]"""
import sys, time, json, os, types
MOD, DATA, SL, IDX, OUT = sys.argv[1:6]; NR = int(sys.argv[6]) if len(sys.argv) > 6 else 400
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "self_chop.py")).read(); src = src[:src.index('VA, TR = load("hs")')]
sys.argv = ["x", MOD, "-", OUT, "--idx", IDX, "--heads", "16", "--neurons", "99999", "--r", os.environ.get("R", "16")]; exec(src)
from transformers import DynamicCache
hp, np_ = torch.load(IDX, map_location="cpu")["idx"]; S = Slice(hp, np_, A.r).to(dev); S.load_state_dict(torch.load(SL, map_location=dev)["sd"]); S.requires_grad_(False)
raw = [dict(w) for w in S.W]; S.merge(); mer = [dict(w) for w in S.W]; S.lora.to(bf); M.to(dev); torch.set_grad_enabled(False)
def mode(m): S.W, S.merged = (raw, False) if m == "addon" else (mer, True)
# ---- routed experts as one stacked tensor per layer: short inputs go through a padded batch product instead of a loop over 64 experts
THR = [0]; gb = lambda: torch.cuda.max_memory_allocated() / 2 ** 30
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
def use(f):
    for m in MO: m.moe = types.MethodType(f, m)
D_ = json.load(open(DATA)); RW = D_["rows"]; RW = [RW[i] for i in range(0, 400, max(1, 400 // NR))][:NR]
T = lambda s: tk.encode(s, add_special_tokens=False)
pr = lambda n, q: f"Notes:\n{n}\n\nQuestion: {q}\nAnswer:"
PRE = [bos] + T("Answer each question from its notes with a short answer.\n\n" + "".join(f"{pr(n, q)} {a}\n\n" for n, q, a in D_["shots"]))
sy = torch.cuda.synchronize; cache = DynamicCache(); B(input_ids=torch.tensor([PRE], device=dev), past_key_values=cache, use_cache=True); NL_ = {i for i in range(len(tk)) if "\n" in tk.decode([i])}
def answer(n, q, mx=24):
    cache.crop(len(PRE)); x = torch.tensor([T(pr(n, q))], device=dev); L = x.shape[1]; out = []
    for _ in range(mx):
        t = int(M.lm_head(B(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]).argmax())
        if t in NL_ or t == C.eos_token_id: break
        out.append(t); x = torch.tensor([[t]], device=dev)
    return tk.decode(out).strip(), L
def enc2(q, ps):
    head = [bos] + T(f"Question: {q}\n\nPassages:\n"); s = ""; st = []
    for k, x in enumerate(ps): s += ("\n\n" if k else "") + f"[{k+1}] "; st.append(len(s)); s += x.strip()
    e = tk(s, add_special_tokens=False, return_offsets_mapping=True); return head + e["input_ids"] + END, len(head), len(head) + len(e["input_ids"]), e["offset_mapping"], s, st
def chop(q, ps):
    ids, a, b, of, s, st = enc2(q, ps); pk = shape((torch.sigmoid(S(torch.tensor([ids], device=dev), a, b)) > .5).cpu().numpy()); c = np.zeros(len(s) + 1, bool)
    for j, v in enumerate(pk):
        if v: c[(pk[j - 1] and of[j - 1][1]) if j and pk[j - 1] else of[j][0]:max(of[j][1], of[j][0] + 1)] = True
    o1, o2, kept = [], [], 0
    for x, z in zip(ps, st):
        x = x.strip(); d = np.flatnonzero(np.diff(np.r_[0, c[z:z + len(x)].astype(np.int8), 0])).reshape(-1, 2); r = [x[i:j].replace("\n", " ").strip() for i, j in d]; r = [y for y in r if y]
        if not r: continue
        kept += sum(map(len, r)); t = x.split("\n")[0].strip(); y = " ".join(r); o1.append("- " + y); o2.append("- " + (y if y.startswith(t) else f"{t}: {y}"))
    return "\n".join(o1), "\n".join(o2), kept / max(1, sum(len(p.strip()) for p in ps))
# ---- check: the stacked experts give the same numbers; then the best switch point for long and for short inputs
xs = torch.tensor([[bos] + T("\n\n".join(RW[0]["p20"]))], device=dev); sh = xs[:, :200]; use(moe); r1 = B(input_ids=sh).last_hidden_state; use(moe2); THR[0] = 10 ** 9; r2 = B(input_ids=sh).last_hidden_state
log(f"stacked experts vs loop: mean diff {float((r1 - r2).abs().float().mean()):.4f} of {float(r1.abs().float().mean()):.3f} | same top token {float((M.lm_head(r1).argmax(-1) == M.lm_head(r2).argmax(-1)).float().mean()):.3f}")
def ms(f, k=7):
    v = []
    for _ in range(k): sy(); t = time.perf_counter(); f(); sy(); v.append(1000 * (time.perf_counter() - t))
    return float(np.median(v[2:]))
BEST = {}
for nm, x in (("long", xs), ("short", sh), ("one", xs[:, :30])):
    v = {}
    for th in (0, 2000, 8000, 32000, 128000):
        THR[0] = th
        try: v[th] = ms(lambda: B(input_ids=x))
        except torch.OutOfMemoryError: torch.cuda.empty_cache()
    BEST[nm] = min(v, key=v.get); log(f"read {nm} {x.shape[1]} tokens, ms by switch point {({k: round(z) for k, z in v.items()})}")
G = open(f"{OUT}/answers.jsonl", "w"); tt = {}; t0 = time.time()
def timed(k, f): sy(); t = time.perf_counter(); r = f(); sy(); tt.setdefault(k, []).append(1000 * (time.perf_counter() - t)); return r
def first(n, q): x = torch.tensor([[bos] + T(pr(n, q))], device=dev); THR[0] = BEST["long" if x.shape[1] > 1000 else "short" if x.shape[1] > 60 else "one"]; return x
for i, r in enumerate(RW):
    q = r["q"]; A_ = {}; info = {}
    for n in ("20", "48"):
        mode("merged"); c1, c2, kp = chop(q, r["p" + n]); full = "\n\n".join(r["p" + n]); info["kept" + n] = kp; A_["full" + n], A_["chops" + n], A_["chopst" + n] = full, c1, c2
        xf, xc, xe = first(full, q), first(c2, q), torch.tensor([(e := enc2(q, r["p" + n]))[0]], device=dev)
        for k, x in (("full", xf), ("chops", xc)): THR[0] = BEST["long" if x.shape[1] > 1000 else "short" if x.shape[1] > 60 else "one"]; timed(f"{k}{n}", lambda: M.lm_head(B(input_ids=x).last_hidden_state[:, -1])); tt.setdefault(f"tok_{k}{n}", []).append(x.shape[1])
        for m in ("merged", "addon"): mode(m); timed(f"slice_{m}{n}", lambda: S(xe, e[1], e[2]))
    A_["small20"], A_["perfect20"], A_["closed"] = r["small"], r["perfect"], "(no notes)"; THR[0] = 2000
    for k, n in A_.items(): p, L = answer(n or "(no notes)", q); G.write(json.dumps({"arm": k, "row": r["row"], "hops": r["hops"], "pred": p, "ptok": L, "notes": n if not k.startswith("full") else "", **info}, ensure_ascii=False) + "\n")
    G.flush()
    if i in (4, 19) or (i + 1) % 50 == 0: log(f"{i+1}/{len(RW)} rows, {(time.time()-t0)/(i+1):.2f} s a row | peak {gb():.1f} GiB")
z = {k: np.array(v[3:]) for k, v in tt.items()}
for n in ("20", "48"):
    for m in ("merged", "addon"):
        tot = z[f"slice_{m}{n}"] + z["chops" + n]; log(f"TIME {n} passages, {m}: read all {np.median(z['full'+n]):.0f} ms ({z['tok_full'+n].mean():.0f} tokens) | slice {np.median(z[f'slice_{m}{n}']):.0f} + read chops {np.median(z['chops'+n]):.0f} ({z['tok_chops'+n].mean():.0f} tokens) = {np.median(tot):.0f} ms | speed-up {np.median(z['full'+n]/tot):.2f}x")
json.dump(tt, open(f"{OUT}/times.json", "w")); log("ANS DONE")
