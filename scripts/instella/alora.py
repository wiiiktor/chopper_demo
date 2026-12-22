"""LoRA for the answerer: on every attention projection and the shared expert of the FULL Instella; switch on/off with set_on()."""
import torch, torch.nn as nn
ON = [True]
class LL(nn.Module):
    def __init__(self, base, r):
        super().__init__(); self.base = base; self.A = nn.Parameter(torch.randn(r, base.in_features) / base.in_features ** .5); self.B = nn.Parameter(torch.zeros(base.out_features, r))
    @property
    def weight(self): return self.base.weight
    def forward(self, x):
        y = self.base(x)
        return y + (x.to(self.A.dtype) @ self.A.t() @ self.B.t()).to(y.dtype) if ON[0] else y
ATT = ("q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "gate_proj"); MLP = ("gate_proj", "up_proj", "down_proj")
def add(M, r=16, dev="cuda"):
    mods = {}
    for i, l in enumerate(M.model.layers):
        for owner, names, tag in ((l.self_attn, ATT, "a"), (getattr(l.mlp, "shared_experts", None), MLP, "s")):
            if owner is None: continue
            for n in names:
                b = getattr(owner, n, None)
                if isinstance(b, nn.Linear): w = LL(b, r).to(dev); setattr(owner, n, w); mods[f"{i}.{tag}.{n}"] = w
    return mods
def state(mods): return {k: {"A": m.A.detach().cpu(), "B": m.B.detach().cpu()} for k, m in mods.items()}
def load(mods, sd):
    with torch.no_grad():
        for k, m in mods.items(): m.A.copy_(sd[k]["A"]); m.B.copy_(sd[k]["B"])
def set_on(v): ON[0] = v
