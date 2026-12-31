"""Benchmark de bout en bout (recherche + génération + garde-fous), avant/après.

Mesure sur les 40 questions + 8 hors périmètre (data/eval/questions.json) et les cas signalés
(data/eval/robustesse/cas_signales.json), avec le générateur choisi :
  - refus à tort, refus corrects, précision des citations (mêmes définitions que
    src/eval_rag.generation_metrics) ;
  - affirmations non justifiées dans les réponses AFFICHÉES, mesurées par le vérificateur NLI
    utilisé comme instrument de mesure (sur toutes les configurations, y compris sans G6) ;
  - temps par étape (recherche, reranking, génération, vérification), P50 / P95 ;
  - VRAM maximale (nvidia-smi échantillonné toutes les 0,2 s pendant toute l'exécution).

    python tools/bench_e2e.py --label avant --generator qwen --no-verify --no-synonyms
    python tools/bench_e2e.py --label apres --generator qwen
Résultats : results/benchmarks/e2e_<label>/ (lignes .jsonl et summary.json).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# --src : version du code à mesurer (ex. la copie d'avant les corrections) ; verify_claims.py
# (instrument) et eval_rag.py (métriques) sont pris dans src/ s'ils manquent dans cette copie.
_src = next((sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == "--src"), None)
sys.path.insert(0, str(ROOT / "src"))
if _src:
    sys.path.insert(0, str(Path(_src).resolve()))


class VramSampler(threading.Thread):
    def __init__(self, period=0.2):
        super().__init__(daemon=True)
        self.period, self.peak, self.stop_flag = period, 0, False

    def run(self):
        while not self.stop_flag:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.peak = max(self.peak, int(out.split()[0]))
            except Exception:                                   # noqa: BLE001 — pas de GPU
                return
            time.sleep(self.period)


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))], 3) if xs else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--generator", default="qwen")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--no-synonyms", action="store_true")
    ap.add_argument("--rerank-device", default=None, help="cpu | cuda (défaut : auto)")
    ap.add_argument("--min-score", type=float, default=0.01)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--src", default=None, help="dossier src à mesurer (défaut : src/)")
    a = ap.parse_args(argv)
    if a.rerank_device:
        os.environ["RAG_RERANK_DEVICE"] = a.rerank_device
    os.chdir(ROOT)
    sampler = VramSampler()
    sampler.start()

    from dataclasses import replace
    from eval_rag import generation_metrics, load_questions
    from generate import RAGPipeline, extract_citations, make_generator
    from retrieve import HybridRetriever
    from verify_claims import ClaimVerifier

    t_load = time.perf_counter()
    gen = make_generator(a.generator, **({"model": a.model} if a.generator in ("qwen", "local", "gguf", "groq") else {}))
    ret = HybridRetriever(ROOT / "index", cache_size=0)
    if hasattr(ret.config, "legal_synonyms"):
        ret.config = replace(ret.config, legal_synonyms=not a.no_synonyms)
    instrument = ClaimVerifier(device="cpu")             # instrument de mesure (toutes configs)
    kw = {} if a.no_verify else {"verifier": instrument}
    rag = RAGPipeline(ret, gen, k_context=5, min_rerank_score=a.min_score or None, max_tokens=a.max_tokens,
                      articles_path=ROOT / "data/processed/articles.json", **kw)
    ret.retrieve("préchauffage")
    load_s = time.perf_counter() - t_load

    items = [dict(q, jeu="eval") for q in load_questions(ROOT / "data/eval/questions.json")]
    sig = json.loads((ROOT / "data/eval/robustesse/cas_signales.json").read_text(encoding="utf-8"))["cas"]
    items += [{"id": c["id"], "question": c["question"], "perimetre": c["perimetre"],
               "articles_attendus": c.get("articles_attendus", []), "jeu": "signales"} for c in sig]
    if a.limit:
        items = items[: a.limit]

    out_dir = ROOT / "results/benchmarks" / f"e2e_{a.label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out_dir / "rows.jsonl", "w", encoding="utf-8") as f:
        for i, q in enumerate(items, 1):
            t0 = time.perf_counter()
            r = rag.answer(q["question"])
            wall = time.perf_counter() - t0
            st = r.timings.get("retrieval_stages") or {}
            # instrument : affirmations de la réponse AFFICHÉE (hors avertissement)
            shown = None
            if not r.refused:
                arts = {n: c.split("\n", 1)[-1] for n, c in zip(r.context_articles, r.contexts)}
                v = instrument.verify(r.answer, arts, extract_citations)
                shown = {"n": len(v.claims), "non_verifiees": sum(c.status != "verifiee" for c in v.claims),
                         "statuts": [c.status for c in v.claims]}
            row = {"id": q["id"], "jeu": q["jeu"], "question": q["question"], "perimetre": q["perimetre"],
                   "attendus": q.get("articles_attendus") or [], "refused": r.refused,
                   "refusal_reason": r.refusal_reason, "cited_articles": r.cited_articles,
                   "context_articles": r.context_articles, "generator": r.generator,
                   "answer": r.answer, "raw_answer": r.raw_answer,
                   "timings": {**{k: v for k, v in r.timings.items() if k != "usage"},
                               "rerank_s": st.get("rerank_s"), "wall_s": round(wall, 3)},
                   "verification": getattr(r, "verification", None), "affiche": shown}
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(items)}] {q['id']} {wall:5.1f}s refus={r.refused} {r.refusal_reason or ''} "
                  f"cités={r.cited_articles}", flush=True)
    sampler.stop_flag = True

    ev = [r for r in rows if r["jeu"] == "eval"]
    m = generation_metrics(ev)
    def times(key, rs):
        xs = [r["timings"].get(key) for r in rs if r["timings"].get(key) is not None]
        return {"moyenne": round(statistics.mean(xs), 3) if xs else None, "p50": pct(xs, 0.5), "p95": pct(xs, 0.95), "n": len(xs)}
    shown = [r["affiche"] for r in rows if r["affiche"]]
    summary = {
        "label": a.label, "src": a.src or "src", "generator": gen.name, "verify": not a.no_verify, "synonyms": not a.no_synonyms,
        "rerank_device": os.environ.get("RAG_RERANK_DEVICE", "auto"), "chargement_s": round(load_s, 1),
        "eval": m,
        "signales": [{k: r[k] for k in ("id", "question", "refused", "refusal_reason", "cited_articles",
                                          "context_articles")} for r in rows if r["jeu"] == "signales"],
        "affirmations_affichees": {"reponses": len(shown), "affirmations": sum(s["n"] for s in shown),
                                   "non_verifiees": sum(s["non_verifiees"] for s in shown),
                                   "reponses_avec_non_verifiee": sum(s["non_verifiees"] > 0 for s in shown)},
        "temps_s": {k: times(k, rows) for k in ("retrieval_s", "rerank_s", "generation_s", "verify_s", "wall_s")},
        "vram_max_mib": sampler.peak,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "signales"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
