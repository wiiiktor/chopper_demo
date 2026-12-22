"""Train the answerer add-on (alora.py LoRA on the full Instella): notes + question -> " ANSWER" or " SEARCH: <question>" (mk_answerer.py rows).
Loss on the target tokens only, one row per forward, 8 rows per update, one pass, lr flat then a linear anneal over the last 15%.
Test = the 800 decide rows (400 questions complete + one fact removed): decision accuracy per side and word-F1 of the written search.
usage: ans_train.py <model> <data dir> <out dir> [--r 16] [--lr 1e-4] [--rows N] [--search-w 1.0]"""
import sys, os, json, time, re, random, types, argparse
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--r", type=int, default=16); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--rows", type=int, default=0); ap.add_argument("--acc", type=int, default=8); ap.add_argument("--nev", type=int, default=800); ap.add_argument("--search-w", type=float, default=1.0); X = ap.parse_args()   # --search-w: loss weight of SEARCH rows (2.86 = balances 27,774 ANSWER / 9,719 SEARCH)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "self_chop.py")).read(); src = src[:src.index('VA, TR = load("hs")')]
sys.argv = ["x", X.model, "-", X.out, "--idx", "-"]; exec(src)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import alora
mods = alora.add(M, X.r, dev); M.to(dev); P = [p for m in mods.values() for p in (m.A, m.B)]; [p.requires_grad_(True) for p in P]
log(f"answerer LoRA r{X.r}: {len(mods)} matrices, {sum(p.numel() for p in P)/1e6:.1f}M trained")
THR = [2000]
for m in MO:
    m.st = [torch.stack([getattr(e, k).weight.data for e in m.experts]) for k in ("gate_proj", "up_proj", "down_proj")]
    for k, t in zip(("gate_proj", "up_proj", "down_proj"), m.st):
        for j, e in enumerate(m.experts): getattr(e, k).weight.data = t[j]
    torch.cuda.empty_cache()
def moe2(self, h, ix, w):
    n, k = ix.shape; e = ix.reshape(-1); o = e.argsort(stable=True); es = e[o]; c = torch.bincount(e, minlength=64); mx = max(c.tolist())
    if 64 * mx > THR[0]: return moe(self, h, ix, w)
    tok = torch.arange(n, device=h.device).repeat_interleave(k)[o]; pos = torch.arange(n * k, device=h.device) - (c.cumsum(0) - c)[es]
    Xs = h.new_zeros(64, mx, h.shape[1]); Xs[es, pos] = h[tok]; g, u, d = self.st
    Y = torch.bmm(F.silu(torch.bmm(Xs, g.transpose(1, 2))) * torch.bmm(Xs, u.transpose(1, 2)), d.transpose(1, 2))
    return torch.zeros_like(h).index_add_(0, tok, Y[es, pos] * w.reshape(-1)[o].to(h.dtype)[:, None])
for m in MO: m.moe = types.MethodType(moe2, m)
T = lambda s: tk.encode(s, add_special_tokens=False); NLT = T("\n")
TR = [json.loads(l) for l in open(f"{X.data}/train.jsonl")]; random.Random(1).shuffle(TR); TR = TR[:X.rows] if X.rows else TR
TE = [json.loads(l) for l in open(f"{X.data}/test.jsonl")][:X.nev]
NL_ = {i for i in range(len(tk)) if "\n" in tk.decode([i])}
def gen(p, mx=40):
    x = torch.tensor([[bos] + T(p)], device=dev); out = []; cache = None
    from transformers import DynamicCache
    cache = DynamicCache()
    for _ in range(mx):
        t = int(M.lm_head(B(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]).argmax())
        if t in NL_ or t == C.eos_token_id: break
        out.append(t); x = torch.tensor([[t]], device=dev)
    return tk.decode(out).strip()
w_ = lambda s: re.findall(r"\w+", s.lower())
def f1(a, b):
    a, b = w_(a), w_(b); c = sum(min(a.count(x), b.count(x)) for x in set(a))
    return 0 if not c else 2 * c / (len(a) + len(b))
def evaluate(tag):
    M.eval(); ok = {"ANSWER": [], "SEARCH": []}; fs = []
    with torch.no_grad():
        for r in TE:
            g = gen(r["p"]); want = "SEARCH" if "SEARCH" in r["t"] else "ANSWER"; got = "SEARCH" if g.upper().startswith("SEARCH") else "ANSWER" if g.upper().startswith("ANSWER") else "?"
            ok[want].append(got == want)
            if want == "SEARCH" and got == "SEARCH": fs.append(f1(g.split(":", 1)[-1], r["t"].split(":", 1)[1]))
    log(f"EVAL {tag} | complete notes -> ANSWER {np.mean(ok['ANSWER']):.3f} | one fact missing -> SEARCH {np.mean(ok['SEARCH']):.3f} | search question word-F1 {np.mean(fs) if fs else 0:.3f} ({len(fs)})")
opt = torch.optim.AdamW(P, lr=X.lr, weight_decay=0.0); NS = len(TR) // X.acc; t0 = time.time(); run = []
log(f"{len(TR)} rows, {NS} updates of {X.acc} rows | SEARCH loss weight {X.search_w}")
for s in range(NS):
    lr = X.lr * min(1.0, (NS - s) / (0.15 * NS)); [g.__setitem__("lr", lr) for g in opt.param_groups]
    for r in TR[s * X.acc:(s + 1) * X.acc]:
        a = [bos] + T(r["p"]); b = T(r["t"]) + NLT; ids = torch.tensor([a + b], device=dev)
        h = B(input_ids=ids).last_hidden_state[0, len(a) - 1:-1]; loss = F.cross_entropy(M.lm_head(h).float(), torch.tensor(b, device=dev)) / X.acc * (X.search_w if "SEARCH" in r["t"] else 1.0)
        loss.backward(); run.append(float(loss) * X.acc / (X.search_w if "SEARCH" in r["t"] else 1.0))
    torch.nn.utils.clip_grad_norm_(P, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    if (s + 1) % 50 == 0: log(f"step {s+1}/{NS} | loss {np.mean(run[-400:]):.4f} | lr {lr:.2e} | {(time.time()-t0)/(s+1)/X.acc:.3f} s/row, left {(time.time()-t0)/(s+1)*(NS-s-1)/3600:.1f} h | peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")
    if (s + 1) == NS // 2: evaluate(f"half step {s+1}"); torch.save(alora.state(mods), f"{X.out}/answerer.pt")
torch.save(alora.state(mods), f"{X.out}/answerer.pt"); evaluate(f"FINAL step {NS}"); log("ANSW DONE")
