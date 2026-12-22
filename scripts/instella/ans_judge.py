"""luna judge for ans_test.py (same judge prompt as the hop study) + per-arm table and paired differences. usage: ans_judge.py <dir>"""
import concurrent.futures as cf, json, math, os, sys
os.environ["JUDGE_MODEL"] = "openai/gpt-5.6-luna"; sys.path.insert(0, "/home/wii/Projects/certain/scripts")
from judge_mh_luna import QA, ask
from openai import OpenAI
D = sys.argv[1]; R = {r["row"]: r for r in json.load(open("/media/wii/bigdata/hopstudy/rows.json"))}; X = [json.loads(l) for l in open(f"{D}/answers.jsonl")]
cl = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=open("/home/wii/Projects/certain/.openrouter_key").read().strip()); st = {"in": 0, "out": 0, "unparsed": 0, "errors": 0}
key = lambda x: (x["row"], x["pred"].strip()); memo = {}
def j(k):
    r = R[k[0]]; al = (" (also: " + "; ".join(r["aliases"]) + ")") if r["aliases"] else ""; return k, ask(cl, QA.format(q=r["q"], gold=r["a"], alias=al, pred=k[1] or "(no answer)"), st)
with cf.ThreadPoolExecutor(16) as ex: memo = dict(ex.map(j, {key(x) for x in X}))
for x in X: x["ok"] = memo[key(x)]
open(f"{D}/judged.jsonl", "w").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in X); print("judge", st, "| None verdicts", sum(v is None for v in memo.values()))
A = {}
for x in X: A.setdefault(x["arm"], {})[x["row"]] = x
for a, v in A.items():
    h = {k: [bool(x["ok"]) for x in v.values() if x["hops"] == k] for k in (1, 2, 3, 4)}; print(f"{a:10s} correct {100*sum(map(sum, h.values()))/len(v):.1f}% | by hop " + " / ".join(str(round(100 * sum(z) / len(z))) for z in h.values()) + f" | prompt tokens {sum(x['ptok'] for x in v.values())/len(v):.0f}")
for a, b in (("chops20", "full20"), ("chopst20", "full20"), ("chops48", "full48"), ("chopst48", "full48"), ("full48", "full20"), ("chops48", "chops20"), ("chops20", "small20"), ("perfect20", "chops20")):
    w = sum(bool(A[a][r]["ok"]) and not A[b][r]["ok"] for r in A[a]); l = sum(bool(A[b][r]["ok"]) and not A[a][r]["ok"] for r in A[a]); n = len(A[a]); d = (w - l) / n; se = math.sqrt(max(0, (w + l) / n - d * d) / n); print(f"{a} - {b}: {100*d:+.1f} points ± {196*se:.1f} (wins {w}, losses {l})")
