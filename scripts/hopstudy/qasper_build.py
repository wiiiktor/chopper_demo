#!/usr/bin/env python3
"""QASPER (CC BY 4.0) -> chopper rows: questions over scientific papers (user 2026-11-10 approved dataset 4, long technical documents).
Pool = 16 paragraphs of the SAME paper ("<section>\\n<paragraph>"): every evidence paragraph + the others ranked by word overlap
with the question (hard distractors) and random fill. Labels = the annotators' highlighted evidence (sentences) + the section line
of each evidence paragraph; unanswerable questions = no spans, allin 0. First annotator only. Train split -> ctx_qasper, dev -> ctx_qasperval.
usage: qasper_build.py <qasper dir> <pack dir>"""
import json, random, re, sys
QD, PK = sys.argv[1:3]; rng = random.Random(0)
W = lambda t: set(re.findall(r"[a-z0-9]+", t.lower())) - set("the a an of in on at to for and or is was were are be by with as from that this which what how do does we our".split())
for split, name in (("train", "qasper"), ("dev", "qasperval")):
    D = json.load(open(f"{QD}/qasper-{split}-v0.3.json")); n = 0; st = {"rows": 0, "unans": 0, "no_evidence_found": 0}
    with open(f"{PK}/ctx_{name}.jsonl", "w") as fc, open(f"{PK}/qw_{name}.jsonl", "w") as fq:
        for pid, p in D.items():
            paras = [(s["section_name"] or "", pg) for s in p["full_text"] for pg in s["paragraphs"] if pg and len(pg.split()) > 8]
            if len(paras) < 4:
                continue
            for q in p["qas"]:
                a = q["answers"][0]["answer"]; un = a["unanswerable"]
                ev = [e for e in a["evidence"] if e and not e.startswith("FLOAT SELECTED")]
                eidx = [i for i, (_, pg) in enumerate(paras) if any(e.strip() == pg.strip() or e.strip() in pg for e in ev)]
                if not un and not eidx:
                    st["no_evidence_found"] += 1; continue
                qw = W(q["question"]); rest = [i for i in range(len(paras)) if i not in eidx]
                rest.sort(key=lambda i: -len(qw & W(paras[i][1]))); pick = eidx + rest[:8]
                pick += rng.sample([i for i in rest if i not in pick], min(16 - len(pick), len(rest) - len(set(rest) & set(pick)))) if len(pick) < 16 else []
                pick = pick[:16]; rng.shuffle(pick)
                ps, spans = [], []
                for k, i in enumerate(pick):
                    sec, pg = paras[i]; text = (sec.split(":::")[-1].strip() + "\n" if sec else "") + pg
                    ps.append({"pos": k, "cid": -1, "text": text, "group": -1})
                    if i in eidx and not un:
                        hl = [h for h in a["highlighted_evidence"] if h and h in pg] or [pg]
                        for h in hl:
                            j = text.find(h)
                            if j >= 0:
                                spans.append([k, j, j + len(h)])
                        if sec:
                            spans.append([k, 0, len(text.split("\n", 1)[0])])
                ans = "; ".join(a["extractive_spans"]) or a["free_form_answer"] or ("yes" if a["yes_no"] else "no" if a["yes_no"] is not None else "")
                fc.write(json.dumps({"dataset": name, "split": name, "row": n, "question": q["question"], "answer": ans, "groups": [], "allin": 0.0 if un else 1.0,
                                     "passages": ps}, ensure_ascii=False) + "\n")
                fq.write(json.dumps({"dataset": name, "split": name, "row": n, "spans": spans, "steps": [], "miss": []}) + "\n")
                n += 1; st["rows"] += 1; st["unans"] += un
    print(name, st, flush=True)
