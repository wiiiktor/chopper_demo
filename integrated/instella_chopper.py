"""Integrated chopper on AMD Instella-MoE-16B-A3B-Base: a slice of the model itself (all 16 attention heads + the shared
expert of every layer, no routed experts: 936M weights, 41% of what the model uses per token) plus a LoRA (r128,
119M) and a linear KEEP head. The slice reads the question and the passages, then the passages a second time, and
marks every token of the second reading keep or drop. The kept spans are the chops: exact quotes.

Round 2 (after a search): pass `searching_for` and `already_found`; the slice then keeps only what is still missing.

    from instella_chopper import InstellaChopper
    ch = InstellaChopper()                                   # downloads amd/Instella-MoE-16B-A3B-Base + wiiiktor/chopper_instella
    for c in ch.chop("Who directed the film that won ...?", passages): print(c["passage"], c["text"])

Memory: the base model is loaded on the CPU (about 32 GB of RAM in bf16); only the slice, the embedding and the norms
go to the GPU (about 3 GB). Licence of the weights: research only (AMD ResearchRAIL, as Instella). This code: MIT.
"""
import argparse, json, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.deepseek_v3.modeling_deepseek_v3 import apply_rotary_pos_emb_interleave as _rope
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

KEYS = ["q", "kva", "kvb", "g", "o", "gate", "up", "down"]
BF = torch.bfloat16


class InstellaChopper:
    def __init__(self, base="amd/Instella-MoE-16B-A3B-Base", weights="wiiiktor/chopper_instella", device="cuda"):
        self.dev = dev = device
        wf = weights if weights.endswith(".safetensors") else hf_hub_download(weights, "chopper_instella.safetensors")
        W = load_file(wf)
        self.tk = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        M = AutoModelForCausalLM.from_pretrained(base, dtype=BF, device_map="cpu", trust_remote_code=True, attn_implementation="sdpa").eval().requires_grad_(False)
        C = M.config; self.B = B = M.model; self.Ls = Ls = B.layers
        self.R, self.DR, self.DN, self.DV = C.kv_lora_rank, C.qk_rope_head_dim, C.qk_nope_head_dim, C.v_head_dim; DQ = self.DN + self.DR
        self.bos = C.bos_token_id; self.END = self.tk.encode("\n\nEnd of passages.", add_special_tokens=False)
        for m in [B.embed_tokens, B.norm, B.rotary_emb] + [x for l in Ls for x in (l.input_layernorm, l.post_attention_layernorm, l.self_attn.kv_a_layernorm)]: m.to(dev)
        self.W = []
        for i, l in enumerate(Ls):                                   # copy the slice, add LoRA (B @ A), keep bf16 on the GPU
            hp, np_ = W[f"idx.{i}.heads"].long(), W[f"idx.{i}.neurons"].long()
            a = l.self_attn; f = getattr(l.mlp, "shared_experts", l.mlp); ix = lambda k: (hp[:, None] * k + torch.arange(k)).reshape(-1)
            w = {"q": a.q_proj.weight[ix(DQ)], "kva": a.kv_a_proj_with_mqa.weight, "kvb": a.kv_b_proj.weight[ix(self.DN + self.DV)], "g": a.gate_proj.weight[ix(self.DV)],
                 "o": a.o_proj.weight[:, ix(self.DV)], "gate": f.gate_proj.weight[np_], "up": f.up_proj.weight[np_], "down": f.down_proj.weight[:, np_]}
            self.W.append({k: (v.float() + W[f"lora.{i}.{k}.B"].float() @ W[f"lora.{i}.{k}.A"].float()).to(BF).to(dev).contiguous() for k, v in w.items()})
            self.W[-1]["scaling"] = a.scaling
        self.keep_w, self.keep_b = W["keep.weight"].float().to(dev), W["keep.bias"].float().to(dev)
        for l in Ls: l.mlp = None; l.self_attn.q_proj = l.self_attn.kv_a_proj_with_mqa = l.self_attn.kv_b_proj = l.self_attn.o_proj = l.self_attn.gate_proj = None
        M.lm_head = None; del M; import gc; gc.collect()

    # ---- the slice
    def _cs(self, n):
        return self.B.rotary_emb(torch.zeros(1, 1, 1, dtype=BF, device=self.dev), position_ids=torch.arange(n, device=self.dev)[None])

    def _block(self, i, x, cs):
        l = self.Ls[i]; w = self.W[i]; L = lambda k, z: F.linear(z, w[k]); R, DR, DN, DV = self.R, self.DR, self.DN, self.DV
        z = l.input_layernorm(x); B_, T, _ = z.shape; h = w["q"].shape[0] // (DN + DR)
        q = L("q", z).view(B_, T, h, DN + DR).transpose(1, 2); qn, qp = q.split([DN, DR], -1); c, k = L("kva", z).split([R, DR], -1)
        c = l.self_attn.kv_a_layernorm(c); qp, k = _rope(qp, k[:, None], *cs); qp, k = qp.to(z.dtype), k[:, 0].to(z.dtype)
        kn, v = L("kvb", c).view(B_, T, h, DN + DV).transpose(1, 2).split([DN, DV], -1)
        y = F.scaled_dot_product_attention(torch.cat([qn, qp], -1), torch.cat([kn, k[:, None].expand(-1, h, -1, -1)], -1), v, is_causal=True, scale=w["scaling"])
        att = L("o", y.transpose(1, 2).reshape(B_, T, h * DV) * torch.sigmoid(L("g", z)))
        u = l.post_attention_layernorm(x)                            # FarSkip: attention and MLP read the same input
        return x + att + L("down", F.silu(L("gate", u)) * L("up", u))

    @torch.no_grad()
    def _keep(self, x, a, b):
        s = torch.cat([x, x[:, a:b]], 1); cs = self._cs(s.shape[1]); h = self.B.embed_tokens(s)
        for i in range(len(self.Ls)): h = self._block(i, h, cs)
        return torch.sigmoid(F.linear(self.B.norm(h[:, x.shape[1]:]).float(), self.keep_w[None] if self.keep_w.dim() == 1 else self.keep_w, self.keep_b))[0, :, 0]

    # ---- text in, chops out
    def _enc(self, q, ps):
        head = [self.bos] + self.tk.encode(f"Question: {q}\n\nPassages:\n", add_special_tokens=False); s = ""; st = []
        for k, x in enumerate(ps): s += ("\n\n" if k else "") + f"[{k+1}] "; st.append(len(s)); s += x.strip()
        e = self.tk(s, add_special_tokens=False, return_offsets_mapping=True); ids, of = e["input_ids"][:6000], e["offset_mapping"][:6000]
        return head + ids + self.END, len(head), len(head) + len(ids), of, s, st

    @staticmethod
    def _shape(q):                                                   # join gaps of <= 5 tokens, drop runs of < 4 tokens (as in training eval)
        d = np.diff(np.r_[0, q.astype(np.int8), 0]); r = list(zip(np.where(d == 1)[0], np.where(d == -1)[0])); q = q.copy()
        for (_, b), (a, _2) in zip(r, r[1:]):
            if a - b <= 5: q[b:a] = True
        d = np.diff(np.r_[0, q.astype(np.int8), 0])
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if b - a < 4: q[a:b] = False
        return q

    def keep_mask(self, question, passages, searching_for=None, already_found=None, threshold=0.5):
        """-> (character mask over the joined passage text, joined text, start of each passage in it)"""
        q = question.strip()
        if searching_for is not None:
            af = [a if a.startswith("- ") else "- " + a for a in (already_found or [])]
            q = f"{q}\n\nSearching for: {searching_for.strip()}\n\nAlready found:\n" + ("\n".join(af) if af else "(nothing)")
        ids, a, b, of, s, st = self._enc(q, passages)
        pk = self._shape((self._keep(torch.tensor([ids], device=self.dev), a, b) > threshold).cpu().numpy()); c = np.zeros(len(s) + 1, bool)
        for j, v in enumerate(pk):
            if v: c[(of[j - 1][1] if j and pk[j - 1] else of[j][0]):max(of[j][1], of[j][0] + 1)] = True
        return c, s, st

    def chop(self, question, passages, searching_for=None, already_found=None, threshold=0.5):
        """-> list of {"passage": index, "start", "end" (characters in passages[index].strip()), "text"}"""
        c, s, st = self.keep_mask(question, passages, searching_for, already_found, threshold); out = []
        for k, p0 in enumerate(st):
            t = passages[k].strip(); d = np.diff(np.r_[0, c[p0:p0 + len(t)].astype(np.int8), 0])
            for x, y in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                seg = t[x:y].strip()
                if seg: x += t[x:y].find(seg); out.append({"passage": k, "start": int(x), "end": int(x + len(seg)), "text": seg})
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="chop passages with the Instella integrated chopper")
    p.add_argument("--question", required=True); p.add_argument("--passages", required=True, help=".jsonl with 'text' (and optional 'title') or .json list of strings")
    p.add_argument("--base", default="amd/Instella-MoE-16B-A3B-Base"); p.add_argument("--weights", default="wiiiktor/chopper_instella")
    p.add_argument("--searching-for"); p.add_argument("--already-found", nargs="*"); A = p.parse_args()
    if A.passages.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(A.passages) if l.strip()]; ps = [(r.get("title", "") + "\n" + r["text"]).strip() for r in rows]
    else: ps = json.load(open(A.passages))
    ch = InstellaChopper(A.base, A.weights)
    for c in ch.chop(A.question, ps, A.searching_for, A.already_found): print(f"[{c['passage']+1}] {c['text']}")
