"""
Évaluation du retrieval : Recall@1/@5/@10 et MRR@10, au niveau ARTICLE.

    Recall@k(q) = |articles attendus ∩ top-k articles| / |articles attendus|
    MRR@10(q)   = 1 / rang du premier article attendu (0 s'il n'est pas dans le top 10)

Les métriques sont moyennées sur les 40 questions dans le périmètre, globalement et
par type (lexical / sémantique / multi). Les 8 questions hors périmètre n'ont pas
d'article attendu : on enregistre seulement le meilleur score de reranking, qui
servira à calibrer le refus à l'étape 5 (comparaison avec les questions dans le
périmètre).

Configurations évaluées par défaut (ablation) :
    dense | bm25 | dense+bm25 (RRF) | dense+bm25+rerank

Sorties :
    results/retrieval_eval.json   détail par question et par configuration
    results/retrieval.md          tableau récapitulatif

Usage :
    python src/eval_retrieval.py [--configs dense,bm25,dense+bm25,dense+bm25+rerank]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieve import HybridRetriever, RetrieverConfig, RERANK_MODEL, RERANK_REVISION  # noqa: E402

KS = (1, 5, 10)
CONFIGS = {
    "dense": RetrieverConfig(use_bm25=False, use_rerank=False),
    "bm25": RetrieverConfig(use_dense=False, use_rerank=False),
    "dense+bm25": RetrieverConfig(use_rerank=False),
    "dense+bm25+rerank": RetrieverConfig(),
}


def recall_at(expected: list[int], ranked: list[int], k: int) -> float:
    return len(set(expected) & set(ranked[:k])) / len(set(expected))


def mrr(expected: list[int], ranked: list[int], k: int = 10) -> float:
    for i, n in enumerate(ranked[:k], start=1):
        if n in expected:
            return 1.0 / i
    return 0.0


def summarize(rows: list[dict]) -> dict:
    out = {f"recall@{k}": round(mean(r[f"recall@{k}"] for r in rows), 4) for k in KS}
    out["mrr@10"] = round(mean(r["mrr@10"] for r in rows), 4)
    out["n"] = len(rows)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="data/eval/questions.json", type=Path)
    ap.add_argument("--index", default="index")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--out", default="results", type=Path)
    ap.add_argument("--name", default="retrieval",
                    help="préfixe des fichiers de sortie (ex. retrieval_keywords)")
    a = ap.parse_args(argv)

    qs = json.loads(a.questions.read_text(encoding="utf-8"))
    inq, outq = qs["questions"], qs["hors_perimetre"]
    retriever = HybridRetriever(a.index)
    retriever.retrieve("préchauffage des modèles")      # charge les modèles hors chronométrage

    results: dict = {"configs": {}}
    for name in a.configs.split(","):
        cfg = CONFIGS[name]
        rows, t0 = [], time.time()
        for q in inq:
            hits = retriever.retrieve(q["question"], config=cfg, top_k=max(KS))
            ranked = [h.numero_article for h in hits]
            row = {"id": q["id"], "type": q["type"], "categorie": q["categorie"],
                   "attendus": q["articles_attendus"], "top10": ranked,
                   "mrr@10": mrr(q["articles_attendus"], ranked),
                   "top_score": round(hits[0].score, 4) if hits else None}
            row.update({f"recall@{k}": recall_at(q["articles_attendus"], ranked, k) for k in KS})
            rows.append(row)
        out_rows = []
        for q in outq:
            hits = retriever.retrieve(q["question"], config=cfg, top_k=5)
            out_rows.append({"id": q["id"], "categorie": q["categorie"],
                             "top5": [h.numero_article for h in hits],
                             "top_score": round(hits[0].score, 4) if hits else None})
        secs = time.time() - t0
        by_type = {t: summarize([r for r in rows if r["type"] == t])
                   for t in sorted({r["type"] for r in rows})}
        results["configs"][name] = {
            "config": cfg.__dict__, "global": summarize(rows), "par_type": by_type,
            "questions": rows, "hors_perimetre": out_rows,
            "secondes": round(secs, 1), "secondes_par_requete": round(secs / (len(inq) + len(outq)), 2),
        }
        g = results["configs"][name]["global"]
        print(f"{name:<20} R@1={g['recall@1']:.3f} R@5={g['recall@5']:.3f} "
              f"R@10={g['recall@10']:.3f} MRR={g['mrr@10']:.3f}  ({secs:.0f}s)")

    import torch
    results["meta"] = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "questions_file": str(a.questions), "n_in": len(inq), "n_out": len(outq),
        "index_manifest": retriever.manifest,
        "reranker": {"model": RERANK_MODEL, "revision": RERANK_REVISION},
        "python": platform.python_version(), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "note": "retrieval déterministe : HNSW search_ef=200 ≈ recherche exacte, tri stable",
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}_eval.json").write_text(json.dumps(results, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    (a.out / f"{a.name}.md").write_text(render_md(results), encoding="utf-8")
    print(f"-> {a.out / (a.name + '.md')}")
    return 0


def render_md(res: dict) -> str:
    L = ["# Évaluation du retrieval (niveau article)\n",
         f"{res['meta']['n_in']} questions dans le périmètre ; GPU : {res['meta']['gpu']} ; "
         f"{res['meta']['date_utc']}\n",
         "| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 | s/requête |",
         "|---|---|---|---|---|---|"]
    for name, c in res["configs"].items():
        g = c["global"]
        L.append(f"| {name} | {g['recall@1']:.3f} | {g['recall@5']:.3f} | {g['recall@10']:.3f} "
                 f"| {g['mrr@10']:.3f} | {c['secondes_par_requete']} |")
    types = sorted({t for c in res["configs"].values() for t in c["par_type"]})
    for t in types:
        n = next(iter(res["configs"].values()))["par_type"][t]["n"]
        L += [f"\n## Questions de type « {t} » (n={n})\n",
              "| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 |", "|---|---|---|---|---|"]
        for name, c in res["configs"].items():
            g = c["par_type"][t]
            L.append(f"| {name} | {g['recall@1']:.3f} | {g['recall@5']:.3f} | "
                     f"{g['recall@10']:.3f} | {g['mrr@10']:.3f} |")
    L += ["\n## Échecs à k=5 (au moins un article attendu absent du top 5)\n",
          "| Question | Attendus | " + " | ".join(res["configs"]) + " |",
          "|---|---|" + "---|" * len(res["configs"])]
    first = next(iter(res["configs"].values()))["questions"]
    for i, q in enumerate(first):
        cells = []
        fail = False
        for c in res["configs"].values():
            r = c["questions"][i]
            ok = r["recall@5"] == 1.0
            fail |= not ok
            cells.append("✓" if ok else f"✗ {r['top10'][:5]}")
        if fail:
            L.append(f"| {q['id']} | {q['attendus']} | " + " | ".join(cells) + " |")
    if "dense+bm25+rerank" in res["configs"] and res["meta"]["n_out"]:
        c = res["configs"]["dense+bm25+rerank"]
        ins = sorted(r["top_score"] for r in c["questions"])
        outs = sorted(r["top_score"] for r in c["hors_perimetre"])
        L += ["\n## Score du 1er résultat après reranking (pour calibrer le refus)\n",
              f"- Dans le périmètre (n={len(ins)}) : min {ins[0]:.3f}, "
              f"médiane {ins[len(ins)//2]:.3f}, max {ins[-1]:.3f}",
              f"- Hors périmètre (n={len(outs)}) : min {outs[0]:.3f}, "
              f"médiane {outs[len(outs)//2]:.3f}, max {outs[-1]:.3f}",
              "", "| Hors périmètre | Score | Top 5 |", "|---|---|---|"]
        for r in c["hors_perimetre"]:
            L.append(f"| {r['id']} ({r['categorie']}) | {r['top_score']:.3f} | {r['top5']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
