"""SELF version (user 2026-12-20: "i want slice to do both reads"): the slice reads [question + passages + end][passages again] in one causal pass; the
full model never runs (its weights stay on the CPU, only the slice, the norms and the embedding go to the card).
Chopper added to a finished, frozen Instella-MoE-16B-A3B-Base (DeepSeek-V3 layout, gated MLA, FarSkip), 2026-12-20.
Read 1: the full model reads question + passages once; per layer we keep one latent (512 numbers + 32 position numbers) a token.
Read 2: a slice (4 of 16 heads + 2,112 of 2,816 neurons of the shared expert, NO routed experts) reads the passages again, its keys/values rebuilt from
those latents plus its own; LoRA on the slice + a linear KEEP head are the only trained weights. Rows, labels, loss and eval = scripts/nano/nano_train.py.
usage: inst_chop.py <model dir> <data dir> <out dir> [--check] [--speed] [--steps N]"""
import argparse, json, math, os, random, sys, time, types, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.deepseek_v3.modeling_deepseek_v3 import apply_rotary_pos_emb_interleave as rope2
p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("data"); p.add_argument("out"); p.add_argument("--heads", type=int, default=4); p.add_argument("--neurons", type=int, default=2112)
p.add_argument("--r", type=int, default=16); p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--rps", type=int, default=6); p.add_argument("--steps", type=int, default=0); p.add_argument("--ckpt-from", type=int, default=3000)
p.add_argument("--idx", required=True); p.add_argument("--speed", action="store_true"); p.add_argument("--load", default=""); p.add_argument("--eval-every", type=int, default=1000); p.add_argument("--nev", type=int, default=400); p.add_argument("--resume", action="store_true"); p.add_argument("--hs2", default=""); A = p.parse_args()
os.makedirs(A.out, exist_ok=True); dev = "cuda"; bf = torch.bfloat16; torch.manual_seed(0); random.seed(0); torch.set_float32_matmul_precision("high"); LF = open(f"{A.out}/train.log", "a")
def log(s): s = time.strftime("%H:%M:%S ") + s; print(s, flush=True); LF.write(s + "\n"); LF.flush()
tk = AutoTokenizer.from_pretrained(A.model, trust_remote_code=True); M = AutoModelForCausalLM.from_pretrained(A.model, dtype=bf, device_map="cpu", trust_remote_code=True, attn_implementation="sdpa").eval().requires_grad_(False)
C = M.config; B = M.model; Ls = B.layers; NL = len(Ls); D, NH, R, DR, DN, DV = C.hidden_size, C.num_attention_heads, C.kv_lora_rank, C.qk_rope_head_dim, C.qk_nope_head_dim, C.v_head_dim; DQ = DN + DR; bos = C.bos_token_id
END = tk.encode("\n\nEnd of passages.", add_special_tokens=False)
# ---- faster routed experts: one sort per layer instead of 64 searches (same numbers)
def moe(self, h, ix, w):
    n, k = ix.shape; e = ix.reshape(-1); o = e.argsort(stable=True); tok = torch.arange(n, device=h.device).repeat_interleave(k)[o]; w = w.reshape(-1)[o].to(h.dtype); c = torch.bincount(e, minlength=len(self.experts)).tolist()
    out = torch.zeros_like(h); hs = h[tok]; s = 0; ys = []
    for j, m in enumerate(c):
        if m: ys.append(self.experts[j](hs[s:s + m])); s += m
    return out.index_add_(0, tok, torch.cat(ys) * w[:, None])
MO = [l.mlp for l in Ls if hasattr(l.mlp, "experts")]; OLD = MO[0].__class__.moe
def fast(on):
    for m in MO: m.moe = types.MethodType(moe if on else OLD, m)
LAT = [None] * NL
for i, l in enumerate(Ls): l.self_attn.kv_a_proj_with_mqa.register_forward_hook(lambda m, a, y, i=i: LAT.__setitem__(i, y))
for m in [B.embed_tokens, B.norm, B.rotary_emb] + [x for l in Ls for x in (l.input_layernorm, l.post_attention_layernorm, l.self_attn.kv_a_layernorm)]: m.to(dev)
def rot(a, b, cs): return rope2(a, b, *cs)
def cosin(p0, n): return B.rotary_emb(torch.zeros(1, 1, 1, dtype=bf, device=dev), position_ids=torch.arange(p0, p0 + n, device=dev)[None])
@torch.no_grad()
def read1(x, p0=0):
    """full model reads x [1,T] -> per layer (normed latent, roped key part)"""
    h = B(input_ids=x, use_cache=False).last_hidden_state; cs = cosin(0, x.shape[1]); out = []
    for l, y in zip(Ls, LAT): c, k = y.split([R, DR], -1); k = k[:, None]; out.append((l.self_attn.kv_a_layernorm(c), rot(k, k, cs)[0][:, 0].to(bf)))
    return h, out
class LoRA(nn.Module):
    def __init__(self, a, b, r): super().__init__(); self.A = nn.Parameter(torch.randn(r, a) / a ** .5); self.B = nn.Parameter(torch.zeros(b, r))
    def forward(self, x): return F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
KEYS = ["q", "kva", "kvb", "g", "o", "gate", "up", "down"]
class Slice(nn.Module):
    def __init__(self, heads, neur, r):
        """heads/neur: per layer index tensors (most important first)"""
        super().__init__(); self.nh = len(heads[0]); self.W = []; self.merged = False; h = self.nh
        for l, hp, np_ in zip(Ls, heads, neur):
            hp, np_ = hp.cpu(), np_.cpu()
            a = l.self_attn; f = getattr(l.mlp, "shared_experts", l.mlp); ix = lambda k: (hp[:, None] * k + torch.arange(k)).reshape(-1)
            self.W.append({"q": a.q_proj.weight[ix(DQ)], "kva": a.kv_a_proj_with_mqa.weight, "kvb": a.kv_b_proj.weight[ix(DN + DV)], "g": a.gate_proj.weight[ix(DV)], "o": a.o_proj.weight[:, ix(DV)],
                           "gate": f.gate_proj.weight[np_], "up": f.up_proj.weight[np_], "down": f.down_proj.weight[:, np_]}); self.W[-1] = {k: v.detach().to(dev).contiguous() for k, v in self.W[-1].items()}
        dims = lambda n: {"q": (D, h * DQ), "kva": (D, R + DR), "kvb": (R, h * (DN + DV)), "g": (D, h * DV), "o": (h * DV, D), "gate": (D, n), "up": (D, n), "down": (n, D)}
        self.lora = nn.ModuleList([nn.ModuleDict({k: LoRA(*dims(len(z))[k], r) for k in KEYS}) for z in neur]); self.keep = nn.Linear(D, 1); nn.init.zeros_(self.keep.weight); nn.init.constant_(self.keep.bias, -3.)
        self.size = sum(v.numel() for w in self.W for v in w.values())
    def merge(self):
        with torch.no_grad():
            for w, lo in zip(self.W, self.lora):
                for k in KEYS: w[k] = (w[k].float() + lo[k].B.float() @ lo[k].A.float()).to(bf)
        self.merged = True
    def attn(self, i, z, cs, past, mask, causal=False):
        w = self.W[i]; a = Ls[i].self_attn; B_, T, _ = z.shape; h = w["q"].shape[0] // DQ; L = (lambda k, x: F.linear(x, w[k])) if self.merged else (lambda k, x: F.linear(x, w[k]) + self.lora[i][k](x))
        q = L("q", z).view(B_, T, h, DQ).transpose(1, 2); qn, qp = q.split([DN, DR], -1); c, k = L("kva", z).split([R, DR], -1); c = a.kv_a_layernorm(c); qp, k = rot(qp, k[:, None], cs); qp, k = qp.to(z.dtype), k[:, 0].to(z.dtype)
        if past is not None: c, k = torch.cat([past[0], c], 1), torch.cat([past[1], k], 1)
        kn, v = L("kvb", c).view(B_, c.shape[1], h, DN + DV).transpose(1, 2).split([DN, DV], -1)
        y = F.scaled_dot_product_attention(torch.cat([qn, qp], -1), torch.cat([kn, k[:, None].expand(-1, h, -1, -1)], -1), v, attn_mask=mask, is_causal=causal, scale=a.scaling)
        return L("o", y.transpose(1, 2).reshape(B_, T, h * DV) * torch.sigmoid(L("g", z)))
    def block(self, i, x, cs, past, mask):
        l = Ls[i]; w = self.W[i]; L = (lambda k, z: F.linear(z, w[k])) if self.merged else (lambda k, z: F.linear(z, w[k]) + self.lora[i][k](z)); z = l.post_attention_layernorm(x)   # FarSkip: attention and MLP read the same input
        return x + self.attn(i, l.input_layernorm(x), cs, past, mask, past is None) + L("down", F.silu(L("gate", z)) * L("up", z))
    def forward(self, x, a, b):
        """x [1,T] = question + passages + end; -> KEEP logits of the passages x[a:b], taken from their second reading"""
        s = torch.cat([x, x[:, a:b]], 1); n = s.shape[1]; cs = cosin(0, n); h = B.embed_tokens(s); ck = torch.is_grad_enabled() and n >= A.ckpt_from
        for i in range(NL): h = checkpoint(self.block, i, h, cs, None, None, use_reentrant=False) if ck else self.block(i, h, cs, None, None)
        return self.keep(B.norm(h[:, x.shape[1]:]).float())[0, :, 0]
# ---- data (as nano_train.py)
load = lambda f: [tuple(json.loads(l)) for l in open(f"{A.data}/{f}.jsonl")]           # question, passages, spans, dataset
def subset(rg, ps, sp):
    g = sorted({x[0] for x in sp}); n = rg.randint(2, 6); k = set(rg.sample(g, min(len(g), n))); rest = [i for i in range(len(ps)) if i not in k]; rg.shuffle(rest)
    ids = sorted(k | set(rest[:max(0, n - len(k))])); new = {o: i for i, o in enumerate(ids)}; return [ps[i] for i in ids], [[new[i], a, b] for i, a, b in sp if i in new]
def enc(q, ps, sp):
    head = [bos] + tk.encode(f"Question: {q}\n\nPassages:\n", add_special_tokens=False); s = ""; st = []
    for k, x in enumerate(ps): s += ("\n\n" if k else "") + f"[{k+1}] "; st.append(len(s) - (len(x) - len(x.lstrip()))); s += x.strip()
    g = np.zeros(len(s) + 1, bool)
    for i, a, b in sp: g[max(st[i] + a, 0):max(st[i] + b, 0)] = True
    e = tk(s, add_special_tokens=False, return_offsets_mapping=True); ids = e["input_ids"][:6000]; of = e["offset_mapping"][:6000]; return head + ids + END, len(head), len(head) + len(ids), of, g
def shape(q):
    d = np.diff(np.r_[0, q.astype(np.int8), 0]); r = list(zip(np.where(d == 1)[0], np.where(d == -1)[0])); q = q.copy()
    for (_, b), (a, _2) in zip(r, r[1:]):
        if a - b <= 5: q[b:a] = True
    d = np.diff(np.r_[0, q.astype(np.int8), 0])
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if b - a < 4: q[a:b] = False
    return q
def keep_loss(kl, of, g):
    y = torch.tensor([float(g[a:max(b, a + 1)].any()) for a, b in of], device=dev); l = F.binary_cross_entropy_with_logits(kl, y, reduction="none"); return .15 * l[y > 0].mean() + .85 * l[y == 0].mean() if (y > 0).any() else l.mean()
@torch.no_grad()
def ev(S, tag):
    s = ""; out = {}
    for sh in (False, True):
        rg = random.Random(1); t = np.zeros(4)
        for q, ps, sp, ds in VA[:A.nev]:
            if sh: ps, sp = subset(rg, ps, sp)
            ids, a, b, of, g = enc(q, ps, sp); x = torch.tensor([ids], device=dev); pk = shape((torch.sigmoid(S(x, a, b)) > .5).cpu().numpy()); c = np.zeros(len(g), bool)
            for j, v in enumerate(pk):
                if v: c[(pk[j - 1] and of[j - 1][1]) if j and pk[j - 1] else of[j][0]:max(of[j][1], of[j][0] + 1)] = True
            t += [(c & g).sum(), (c & ~g).sum(), (~c & g).sum(), len(g)]
        s += f" | chops {'2-6 passages' if sh else 'full'} P {t[0]/max(1,t[0]+t[1]):.3f} R {t[0]/max(1,t[0]+t[2]):.3f} F1 {2*t[0]/max(1,2*t[0]+t[1]+t[2]):.3f} kept {(t[0]+t[1])/t[3]:.3f}"
    if A.hs2:                                                                          # round 2 (mk_round2.py): find what is still missing, do not re-keep round-1 chops
        t = np.zeros(4); old = np.zeros(2)
        for q, ps, sp, ds, c1 in VA2[:A.nev]:
            ids, a, b, of, g = enc(q, ps, sp); _, _, _, _, o = enc(q, ps, c1); x = torch.tensor([ids], device=dev); pk = shape((torch.sigmoid(S(x, a, b)) > .5).cpu().numpy()); c = np.zeros(len(g), bool)
            for j, v in enumerate(pk):
                if v: c[(pk[j - 1] and of[j - 1][1]) if j and pk[j - 1] else of[j][0]:max(of[j][1], of[j][0] + 1)] = True
            t += [(c & g).sum(), (c & ~g).sum(), (~c & g).sum(), len(g)]; old += [(c & o & ~g).sum(), (o & ~g).sum()]
        s += f" | round 2 P {t[0]/max(1,t[0]+t[1]):.3f} R {t[0]/max(1,t[0]+t[2]):.3f} F1 {2*t[0]/max(1,2*t[0]+t[1]+t[2]):.3f} kept {(t[0]+t[1])/t[3]:.3f} | old chops re-kept {old[0]/max(1,old[1]):.3f}"
    log(f"EVAL {tag}{s}")
VA, TR = load("hs"), load("train"); VA2 = [json.loads(l) for l in open(A.hs2)] if A.hs2 else []
gb = lambda: torch.cuda.max_memory_allocated() / 2 ** 30
log(f"model loaded, {torch.cuda.memory_allocated()/2**30:.1f} GiB | {len(TR)} rows | {torch.cuda.get_device_name()}")
hp, np_ = torch.load(A.idx, map_location="cpu")["idx"]; hp, np_ = [h[:A.heads].to(dev) for h in hp], [n[:A.neurons].to(dev) for n in np_]
blocks = sum(x.numel() for l in Ls for k, x in l.named_parameters() if ".experts." not in k) + len(MO) * 6 * 3 * D * C.moe_intermediate_size
S = Slice(hp, np_, A.r).to(dev)
for l in Ls: l.mlp = None; l.self_attn.q_proj = l.self_attn.kv_a_proj_with_mqa = l.self_attn.kv_b_proj = l.self_attn.o_proj = l.self_attn.gate_proj = None
M.lm_head = None; import gc; gc.collect()
if A.load: d = torch.load(A.load, map_location=dev); S.load_state_dict(d["sd"])
log(f"slice {S.size/1e6:.0f}M = {S.size/blocks:.3f} of the {blocks/1e9:.2f}B block weights used per token | trained {sum(x.numel() for x in S.parameters())/1e6:.1f}M")
if A.speed:
    S.merge(); X = [enc(*r[:3]) for r in VA[:60]]; sy = torch.cuda.synchronize; t1 = []; nt = []
    with torch.no_grad():
        for j, (ids, a, b, _, _) in enumerate(X + X):
            x = torch.tensor([ids], device=dev); sy(); t = time.time(); S(x, a, b); sy()
            if j >= len(X): t1.append(time.time() - t); nt.append(b - a)
    log(f"SPEED median ms, {np.mean(nt):.0f} passage tokens | both reads by the slice {1000*float(np.median(t1)):.0f} | peak {gb():.1f} GiB"); sys.exit(0)
pr = list(S.parameters()); opt = torch.optim.AdamW([{"params": S.lora.parameters(), "lr": A.lr}, {"params": S.keep.parameters(), "lr": 1e-3}], weight_decay=0.); G = [(g, g["lr"]) for g in opt.param_groups]
N = min(A.steps or 10 ** 9, len(TR) // A.rps); rg = random.Random(2); t0 = time.time(); acc = np.zeros(3); P = 10 if N <= 60 else 50; torch.cuda.reset_peak_memory_stats()
def save(): torch.save({"sd": S.state_dict(), "idx": (hp, np_), "step": st + 1}, f"{A.out}/slice.tmp"); torch.save({"opt": opt.state_dict(), "step": st + 1}, f"{A.out}/opt.tmp"); os.replace(f"{A.out}/opt.tmp", f"{A.out}/opt.pt"); os.replace(f"{A.out}/slice.tmp", f"{A.out}/slice.pt")
log(f"training: {N} steps x {A.rps} rows, one pass over {N*A.rps} rows")
if A.load and not A.resume: st = -1; ev(S, "start (loaded)")
st0 = 0
if A.resume:
    d = torch.load(f"{A.out}/slice.pt", map_location=dev); e = torch.load(f"{A.out}/opt.pt", map_location=dev); assert d["step"] == e["step"]; S.load_state_dict(d["sd"]); opt.load_state_dict(e["opt"]); st0 = d["step"]
    for q, ps, sp, _ in TR[:st0 * A.rps]:
        if rg.random() < .5: subset(rg, ps, sp)
    log(f"resumed at step {st0}")
for st in range(st0, N):
    f = min(1, (st + 1) / 100) * min(1, max(.03, (N - st) / (.25 * N)))
    for g, l in G: g["lr"] = l * f
    for q, ps, sp, _ in TR[st * A.rps:(st + 1) * A.rps]:
        if rg.random() < .5: ps, sp = subset(rg, ps, sp)
        ids, a, b, of, g = enc(q, ps, sp); x = torch.tensor([ids], device=dev); l = keep_loss(S(x, a, b), of, g); (l / A.rps).backward(); acc += [float(l.detach()), 1, len(ids)]
    gn = torch.nn.utils.clip_grad_norm_(pr, 1.)
    if not math.isfinite(float(gn)): log(f"NOT FINITE at step {st}"); sys.exit(1)
    opt.step(); opt.zero_grad(set_to_none=True)
    if (st + 1) % P == 0: e = (time.time() - t0) / (st + 1 - st0); log(f"step {st+1}/{N} | KEEP {acc[0]/acc[1]:.4f} | {acc[2]/acc[1]:.0f} tokens a row | grad {float(gn):.2f} | {e/A.rps:.3f} s/row, left {(N-st-1)*e/3600:.1f} h | peak {gb():.1f} GiB"); acc[:] = 0
    if (st + 1) % A.eval_every == 0 and st + 1 < N: ev(S, f"step {st+1}"); save()
ev(S, f"FINAL step {N}"); save(); log("INST DONE")
