import sys, json, time, os, subprocess, statistics
R, name, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, R + "/src"); os.chdir(R)
CFG = {"A_gpu_bs16_512": dict(dev="cuda", bs=16, ml=512, qwen=True, empty=False),
       "B_gpu_bs4_512": dict(dev="cuda", bs=4, ml=512, qwen=True, empty=False),
       "C_gpu_bs16_384": dict(dev="cuda", bs=16, ml=384, qwen=True, empty=False),
       "D_cpu_bs16_512": dict(dev="cpu", bs=16, ml=512, qwen=True, empty=False),
       "E_gpu_bs16_512_empty": dict(dev="cuda", bs=16, ml=512, qwen=True, empty=True),
       "F_gpu_sans_qwen": dict(dev="cuda", bs=16, ml=512, qwen=False, empty=False),
       "G_cpu_sans_qwen": dict(dev="cpu", bs=16, ml=512, qwen=False, empty=False)}[name]
os.environ["RAG_RERANK_DEVICE"] = CFG["dev"]
import torch
def smi():
    try: return int(subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.split()[0])
    except Exception: return -1
gen = None
if CFG["qwen"]:
    from generate import QwenLocalGenerator
    gen = QwenLocalGenerator(model="Qwen/Qwen2.5-1.5B-Instruct")
from retrieve import HybridRetriever
from generate import RAGPipeline
ret = HybridRetriever("index", cache_size=0)
kw = dict(rerank_batch_size=CFG["bs"], rerank_max_length=CFG["ml"])
ret.retrieve("période d'essai", top_k=5, **kw)
rag = RAGPipeline(ret, gen, k_context=5) if gen else None
Q = ["Quelle est la durée légale du travail ?", "article 53", "Combien de jours de congé annuel payé ?",
 "Quelle est la durée de la période d'essai pour un cadre ?", "Que prévoit la loi concernant les heures supplémentaires ?",
 "quels sont les droits du salarié en cas de licenciement abusif ?", "je suis enceinte combien de temps de congé",
 "duree du conje de maternite ?", "Quel est le préavis de démission et quelle indemnité de licenciement ?",
 "c'est quoi le premier salaire un jeune diplômé ?", "comment on divorce au maroc ?",
 "licenciement abusif", "divorce", "Quel est le salaire minimum légal ?", "travail de nuit des femmes",
 "Quelles sont les obligations de l'employeur en matière d'hygiène et de sécurité ?", "délégués des salariés élection"]
rows = []; peak = smi()
for q in Q:
    hits = ret.retrieve(q, top_k=5, **kw)
    t = dict(ret.last_timings); used = smi(); peak = max(peak, used)
    rows.append({"q": q, "rerank_s": round(t.get("rerank_s", 0), 3), "total_s": round(t.get("total_s", 0), 3), "smi_mib": used, "top": [h.numero_article for h in hits]})
    if gen:
        msgs = rag.build_messages(q, [rag.context_block(h) for h in hits])
        gen.generate(msgs, max_tokens=120)
        if CFG["empty"]: torch.cuda.empty_cache()
        peak = max(peak, smi())
rr = [r["rerank_s"] for r in rows]
res = {"config": name, **CFG, "rerank_mean": round(statistics.mean(rr), 3), "rerank_p50": round(statistics.median(rr), 3),
       "rerank_p95": round(sorted(rr)[int(0.95 * (len(rr) - 1) + 0.5)], 3), "rerank_max": max(rr),
       "vram_peak_smi_mib": peak, "torch_max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20) if torch.cuda.is_available() else 0,
       "rows": rows}
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(name, {k: v for k, v in res.items() if k != "rows"}, flush=True)
