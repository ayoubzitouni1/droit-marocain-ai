"""
Benchmarks de latence et de qualité, étape par étape, pour comparer les versions du pipeline
sur les MÊMES données (40 questions + 8 hors périmètre + 22 requêtes par mots-clés).

    python src/benchmark.py env        --label baseline
    python src/benchmark.py retrieval  --label baseline --runs 3
    python src/benchmark.py generation --label baseline --generator groq --runs 2
    python src/benchmark.py report     --label baseline

Sorties dans results/benchmarks/<label>/ :
    env.json                      matériel, versions, révisions des modèles
    retrieval.jsonl               une ligne par (exécution, configuration, requête)
    generation__<générateur>.jsonl une ligne par (exécution, question)
    summary.md / summary.json     tableaux

Méthode
-------
- Les modèles sont chargés et préchauffés (3 requêtes) AVANT tout chronométrage.
- Latences en temps réel (time.perf_counter). Le reranker et l'encodeur renvoient des
  tableaux numpy : le GPU est donc synchronisé quand le chronomètre s'arrête.
- p50 / p95 : percentiles linéaires (numpy) sur toutes les requêtes de toutes les exécutions.
- La qualité du retrieval est calculée sur l'exécution 1, et on vérifie que les classements
  sont identiques d'une exécution à l'autre (« déterministe : oui/non »).
- Génération : la qualité (citations, refus) est donnée par exécution (moyenne et min–max).
  Les nouveaux essais sur quota (HTTP 429) sont comptés : leurs attentes sont dans la latence
  brute, et une latence « hors attentes de quota » est donnée séparément.
- Reprise : une génération déjà enregistrée (même générateur, exécution, question) n'est pas
  refaite. Si le quota d'API est épuisé, on s'arrête proprement ; le rapport affiche n.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import sys
import time
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_rag import ABLATIONS, generation_metrics, load_questions, read_jsonl  # noqa: E402
from eval_retrieval import CONFIGS, KS, mrr, recall_at  # noqa: E402
from retrieve import RERANK_MODEL, RERANK_REVISION, HybridRetriever  # noqa: E402

OUT = Path("results/benchmarks")
STAGES = ["embed_s", "dense_s", "bm25_s", "fuse_s", "rerank_s", "total_s"]
# Réglages de la version d'origine (avant l'étape 3), pour la comparer à armes égales.
PRESETS = {
    "baseline": {"dense_backend": "chroma", "rerank_sort_by_length": False, "rerank_dtype": "fp16",
                 "article_lookup": False, "k_rerank": 30, "query_device": "cuda",
                 "spell_correct": False, "arabic_dense_only": False, "split_multi": False},
    # optimisations de vitesse (étape 3) sans la compréhension de la requête : isole l'apport de
    # cette dernière sur les jeux de robustesse
    "optimized_no_qu": {"spell_correct": False, "arabic_dense_only": False, "split_multi": False},
    "optimized": {},          # valeurs par défaut de RetrieverConfig
}
PACKAGES = ["torch", "transformers", "sentence-transformers", "chromadb", "rank-bm25",
            "bitsandbytes", "accelerate", "gradio", "numpy"]


def apply_overrides(cfg, a):
    """Applique le préréglage (--preset) puis les --set clé=valeur à une RetrieverConfig."""
    over = dict(PRESETS[a.preset])
    types = {f.name: f.type for f in fields(cfg)}
    for kv in a.set or []:
        k, v = kv.split("=", 1)
        t = types[k]
        over[k] = (v.lower() in ("1", "true", "oui")) if t in ("bool", bool) else             int(v) if t in ("int", int) else float(v) if t in ("float", float) else v
    return replace(cfg, **over)


ROBUSTNESS = {"arabe": "questions_ar.json", "fautes": "questions_fautes.json", "multi": "questions_multi.json",
              "familier": "questions_familieres.json"}
ROBUSTNESS_DIR = Path("data/eval/robustesse")


def query_sets(qpath: Path, kpath: Path, robustness: bool = False,
               only_robustness: bool = False) -> list[tuple[str, dict]]:
    """Jeux standard (questions, hors périmètre, mots-clés) et, en option, les jeux de
    robustesse dérivés des mêmes questions (tools/make_robustness_sets.py)."""
    out: list[tuple[str, dict]] = []
    if not only_robustness:
        q = json.loads(qpath.read_text(encoding="utf-8"))
        k = json.loads(kpath.read_text(encoding="utf-8"))
        out += ([("questions", x) for x in q["questions"]] + [("hors_perimetre", x) for x in q["hors_perimetre"]]
                + [("mots_cles", x) for x in k["questions"]])
    if robustness or only_robustness:
        for name, f in ROBUSTNESS.items():
            d = json.loads((ROBUSTNESS_DIR / f).read_text(encoding="utf-8"))
            out += [(name, x) for x in d["questions"]]
            out += [(f"{name}_hors", x) for x in d.get("hors_perimetre", [])]
    return out


def pct(xs, p):
    return float(np.percentile(np.asarray(xs, dtype=float), p)) if xs else None


def stats(xs) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": mean(xs), "p50": pct(xs, 50), "p95": pct(xs, 95), "max": max(xs)}


# --- env ----------------------------------------------------------------------------
def env_info(index_dir: str) -> dict:
    from importlib.metadata import PackageNotFoundError, version
    import torch
    info: dict = {"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "python": platform.python_version(), "os": platform.platform(),
                  "cpu_count": os.cpu_count(),
                  "kaggle": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
                  "rerank_model": os.environ.get("RAG_RERANK_MODEL") or "BAAI/bge-reranker-v2-m3 (épinglé)",
                  "disk_free_gb": round(shutil.disk_usage(".").free / 1e9, 1)}
    try:
        with open("/proc/meminfo") as f:
            mem = dict(re.findall(r"(\w+):\s+(\d+)", f.read()))
        info["ram_total_gb"] = round(int(mem["MemTotal"]) / 1e6, 1)
        info["ram_available_gb"] = round(int(mem["MemAvailable"]) / 1e6, 1)
    except OSError:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 1e9, 1),
                    gpu_capability=f"{p.major}.{p.minor}", cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version())
    else:
        info["gpu"] = "cpu"
    pk = {}
    for n in PACKAGES:
        try:
            pk[n] = version(n)
        except PackageNotFoundError:
            pk[n] = None
    info["packages"] = pk
    man = Path(index_dir) / "manifest.json"
    if man.exists():
        m = json.loads(man.read_text(encoding="utf-8"))
        info["index"] = {k: m.get(k) for k in ("dense", "chunks_sha256", "hnsw") if k in m}
    info["reranker"] = {"model": RERANK_MODEL, "revision": RERANK_REVISION}
    return info


def cmd_env(a) -> None:
    d = OUT / a.label
    d.mkdir(parents=True, exist_ok=True)
    info = env_info(a.index)
    (d / "env.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "packages"}, ensure_ascii=False, indent=1))


# --- retrieval ----------------------------------------------------------------------
def cmd_retrieval(a) -> None:
    d = OUT / a.label
    d.mkdir(parents=True, exist_ok=True)
    (d / "env.json").write_text(json.dumps(env_info(a.index), ensure_ascii=False, indent=1), encoding="utf-8")
    items = query_sets(a.questions, a.keywords, a.robustness, a.only_robustness)
    r = HybridRetriever(a.index)
    names = a.configs.split(",")
    cfgs = {n: apply_overrides(CONFIGS[n], a) for n in names}
    (d / "retrieval_configs.json").write_text(json.dumps({n: c.__dict__ for n, c in cfgs.items()},
                                                         indent=1), encoding="utf-8")
    for name in names:                                   # préchauffage hors chronomètre
        for _, q in items[:3]:
            r.retrieve(q["question"], config=cfgs[name], top_k=max(KS))
    path = d / "retrieval.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for run in range(1, a.runs + 1):
            for name in names:
                t0 = time.perf_counter()
                for qset, q in items:
                    hits = r.retrieve(q["question"], config=cfgs[name], top_k=max(KS))
                    f.write(json.dumps({"run": run, "config": name, "set": qset, "id": q["id"],
                                        "attendus": q.get("articles_attendus"),
                                        "ranked": [h.numero_article for h in hits],
                                        # score final du 1er résultat : sert à mesurer la barrière G4
                                        "top_score": round(float(hits[0].score), 6) if hits else None,
                                        "timings": r.last_timings}, ensure_ascii=False) + "\n")
                print(f"  exécution {run} {name:<20} {len(items)} requêtes en "
                      f"{time.perf_counter() - t0:.1f} s", flush=True)
    print(f"-> {path}")


G4_THRESHOLDS = (0.005, 0.01, 0.02, 0.05)


def g4_summary(rows: list[dict]) -> dict:
    """Barrière G4 (refus si le meilleur score du reranker < seuil), par jeu et par seuil :
    - dans le périmètre : part BLOQUÉE à tort (questions légitimes refusées sans appeler le LLM) ;
    - hors périmètre : part LAISSÉE PASSER (le LLM devra refuser seul).
    L'arabe est exclu : G4 ne s'y applique pas (voir generate.py)."""
    out: dict = {}
    for qset in dict.fromkeys(r["set"] for r in rows):
        if qset.startswith("arabe") or qset == "mots_cles":
            continue
        sc = [r["top_score"] for r in rows if r["set"] == qset and r.get("top_score") is not None]
        if not sc:
            continue
        hors = qset.endswith("hors") or qset == "hors_perimetre"
        out[qset] = {"n": len(sc), "hors": hors, "median": float(np.median(sc)),
                     **{str(t): (mean(x >= t for x in sc) if hors else mean(x < t for x in sc))
                        for t in G4_THRESHOLDS}}
    return out


def retrieval_summary(rows: list[dict]) -> dict:
    out: dict = {}
    for name in dict.fromkeys(r["config"] for r in rows):
        rr = [r for r in rows if r["config"] == name]
        runs = sorted({r["run"] for r in rr})
        first = {(r["set"], r["id"]): r["ranked"] for r in rr if r["run"] == runs[0]}
        det = all(first[(r["set"], r["id"])] == r["ranked"] for r in rr)
        quality = {}
        for qset in dict.fromkeys(r["set"] for r in rr):
            qs = [r for r in rr if r["run"] == runs[0] and r["set"] == qset and r.get("attendus")]
            if qs:
                quality[qset] = {**{f"recall@{k}": mean(recall_at(r["attendus"], r["ranked"], k) for r in qs)
                                    for k in KS},
                                 "mrr@10": mean(mrr(r["attendus"], r["ranked"]) for r in qs),
                                 # questions doubles : part des requêtes dont TOUS les articles sont dans le top 5
                                 "complet@5": mean(set(r["attendus"]) <= set(r["ranked"][:5]) for r in qs),
                                 "n": len(qs)}
        lat = {s: stats([r["timings"].get(s) for r in rr]) for s in STAGES}
        out[name] = {"runs": len(runs), "deterministe": det, "qualite": quality, "latence_s": lat,
                     "g4": g4_summary([r for r in rr if r["run"] == runs[0]])}
    return out


# --- generation ---------------------------------------------------------------------
def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", s).strip("_")


def cmd_generation(a) -> None:
    from generate import RAGPipeline, make_generator
    d = OUT / a.label
    d.mkdir(parents=True, exist_ok=True)
    qs = load_questions(a.questions)
    if a.limit:
        qs = qs[: a.limit]
    kw = {"model": a.model} if a.model else {}
    if a.generator in ("qwen", "local") and a.no_4bit:
        kw["load_in_4bit"] = False
    gen = make_generator(a.generator, **kw)
    rag = RAGPipeline(HybridRetriever(a.index), gen, k_context=a.k_context, max_tokens=a.max_tokens)
    cfg = apply_overrides(ABLATIONS[a.config], a)
    rag.retriever.retrieve("préchauffage des modèles", config=cfg)
    path = d / f"generation__{_slug(gen.name)}{'__stream' if a.stream else ''}.jsonl"
    done = {(r["run"], r["id"]) for r in read_jsonl(path) if r.get("config") == a.config}
    print(f"{gen.name} · {a.config} · {len(done)} déjà faites", flush=True)
    with open(path, "a", encoding="utf-8") as f:
        for run in range(1, a.runs + 1):
            for i, q in enumerate(qs, 1):
                if (run, q["id"]) in done:
                    continue
                try:
                    if a.stream:
                        r = [ev for ev in rag.answer_stream(q["question"], cfg) if ev["type"] == "final"][0]["answer"]
                    else:
                        r = rag.answer(q["question"], retriever_config=cfg)
                except RuntimeError as e:                # quota épuisé / API indisponible
                    print(f"ARRÊT (exécution {run}, {q['id']}) : {str(e)[:300]}", flush=True)
                    print("Les générations déjà faites sont enregistrées ; relancer plus tard pour reprendre.")
                    return
                row = {"run": run, "id": q["id"], "perimetre": q["perimetre"], "type": q["type"],
                       "attendus": q["articles_attendus"], "config": a.config, "generator": gen.name,
                       "generator_info": gen.info(), "k_context": a.k_context, "max_tokens": a.max_tokens,
                       "retriever_config": cfg.__dict__,
                       **{k: v for k, v in asdict(r).items() if k not in ("question", "contexts")},
                       "answer_chars": len(r.raw_answer or "")}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                t = r.timings
                print(f"  exéc. {run} {i:>2}/{len(qs)} {q['id']} total {t['total_s']:.2f} s "
                      f"(recherche {t['retrieval_s']:.2f}, génération {t['generation_s']:.2f}) "
                      f"refus={r.refusal_reason}", flush=True)
    print(f"-> {path}")


def generation_summary(rows: list[dict]) -> dict:
    runs = sorted({r["run"] for r in rows})
    per_run = [generation_metrics([r for r in rows if r["run"] == k]) for k in runs]

    def agg(key):
        vals = [m[key][0] if isinstance(m[key], (tuple, list)) else m[key] for m in per_run]
        vals = [v for v in vals if v is not None]
        return {"mean": mean(vals), "min": min(vals), "max": max(vals)} if vals else None

    gen_t = [r["timings"]["generation_s"] for r in rows if r["raw_answer"] is not None]
    clean = [r for r in rows if r["raw_answer"] is not None and not r["timings"].get("retries")]
    u = [r["timings"].get("usage") or {} for r in rows if r["raw_answer"] is not None]
    tps = [(r["timings"]["usage"] or {}).get("completion_tokens", 0) / r["timings"]["generation_s"]
           for r in clean if (r["timings"].get("usage") or {}).get("completion_tokens")
           and r["timings"]["generation_s"] > 0]
    return {
        "generator": sorted({r["generator"] for r in rows}), "runs": len(runs),
        "n_par_execution": [sum(r["run"] == k for r in rows) for k in runs],
        "qualite": {k: agg(k) for k in ("citation_precision", "citation_precision_elargie",
                                       "citation_recall", "refus_correct",
                                       "refus_a_tort", "recall@5_contexte")},
        "latence_s": {"recherche": stats([r["timings"]["retrieval_s"] for r in rows]),
                      "reranker": stats([r["timings"].get("retrieval_stages", {}).get("rerank_s") for r in rows]),
                      "generation": stats(gen_t),
                      "generation_hors_attentes_quota": stats([r["timings"]["generation_s"] for r in clean]),
                      "total": stats([r["timings"]["total_s"] for r in rows]),
                      "premier_fragment": stats([r["timings"].get("ttft_s") for r in rows]),
                      "premier_fragment_depuis_question": stats(
                          [r["timings"]["retrieval_s"] + r["timings"]["ttft_s"] for r in rows
                           if r["timings"].get("ttft_s") is not None and not r["timings"].get("retries")])},
        "jetons": {k: stats([x.get(k) for x in u]) for k in ("prompt_tokens", "completion_tokens",
                                                             "reasoning_tokens")},
        "serveur": {k: stats([x.get(k) for x in u]) for k in ("server_total_s", "queue_s")},
        "jetons_par_s": stats(tps),
        "nouveaux_essais_quota": sum(r["timings"].get("retries") or 0 for r in rows),
        "longueur_reponse_car": stats([r["answer_chars"] for r in rows if r["raw_answer"] is not None]),
    }


# --- report -------------------------------------------------------------------------
def ms(s: dict, key="mean") -> str:
    return "—" if not s or s.get("n", 0) == 0 or s.get(key) is None else f"{s[key] * 1000:.1f}"


def sec(s: dict, key="mean") -> str:
    return "—" if not s or s.get("n", 0) == 0 or s.get(key) is None else f"{s[key]:.2f}"


def rng(x: dict | None) -> str:
    if not x:
        return "—"
    return f"{x['mean']:.3f}" if x["min"] == x["max"] else f"{x['mean']:.3f} ({x['min']:.3f}–{x['max']:.3f})"


def cmd_report(a) -> None:
    d = OUT / a.label
    env = json.loads((d / "env.json").read_text(encoding="utf-8")) if (d / "env.json").exists() else {}
    summary: dict = {"label": a.label, "env": env}
    L = [f"# Benchmark — `{a.label}`", "",
         f"Généré par `src/benchmark.py report` le {datetime.now(timezone.utc).isoformat(timespec='seconds')}. "
         "Toutes les valeurs sont mesurées ; aucune n'est estimée.", "", "## Environnement", "",
         "| | |", "|---|---|"]
    for k in ("gpu", "gpu_mem_gb", "gpu_capability", "cuda", "python", "ram_total_gb", "cpu_count",
              "disk_free_gb", "kaggle", "date_utc"):
        if k in env:
            L.append(f"| {k} | {env[k]} |")
    if env.get("packages"):
        L.append("| paquets | " + ", ".join(f"{k} {v}" for k, v in env["packages"].items() if v) + " |")

    rows = read_jsonl(d / "retrieval.jsonl")
    if rows:
        rs = retrieval_summary(rows)
        summary["retrieval"] = rs
        L += ["", "## Recherche (sans génération)", "",
              "Qualité (exécution 1) :", "",
              "| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |",
              "|---|---|---|---|---|---|---|---|---|"]
        for n, s in rs.items():
            q, k = s["qualite"].get("questions", {}), s["qualite"].get("mots_cles", {})
            L.append(f"| {n} | {q.get('recall@1', 0):.3f} | {q.get('recall@5', 0):.3f} | {q.get('recall@10', 0):.3f} | "
                     f"{q.get('mrr@10', 0):.3f} | {k.get('recall@1', 0):.3f} | {k.get('recall@5', 0):.3f} | "
                     f"{k.get('mrr@10', 0):.3f} | {'oui' if s['deterministe'] else '**non**'} |")
        extra = [k for k in ("fautes", "arabe", "multi", "familier") if any(k in s["qualite"] for s in rs.values())]
        if extra:
            L += ["", "Robustesse (mêmes articles attendus que les 40 questions ; R@5 / MRR, et pour « multi » "
                  "la part des requêtes dont tous les articles sont dans le top 5) :", "",
                  "| Configuration | " + " | ".join(f"{k} R@1 | {k} R@5 | {k} MRR" for k in extra) + " | multi complet@5 |",
                  "|---|" + "---|" * (3 * len(extra) + 1)]
            for n, s in rs.items():
                cells = []
                for k in extra:
                    q = s["qualite"].get(k, {})
                    cells += [f"{q.get('recall@1', float('nan')):.3f}", f"{q.get('recall@5', float('nan')):.3f}",
                              f"{q.get('mrr@10', float('nan')):.3f}"]
                mq = s["qualite"].get("multi", {})
                cells.append(f"{mq['complet@5']:.3f}" if mq else "—")
                L.append(f"| {n} | " + " | ".join(cells) + " |")
        g4n = [n for n, s in rs.items() if s.get("g4") and "rerank" in n]
        if g4n:
            L += ["", "Barrière G4 (seuil sur le meilleur score du reranker ; l'app utilise 0,01). "
                  "Dans le périmètre : part **bloquée à tort** ; hors périmètre : part **laissée passer** "
                  "(le LLM doit alors refuser seul) :", "",
                  "| Configuration | jeu | n | médiane | " + " | ".join(f"seuil {t}" for t in G4_THRESHOLDS) + " |",
                  "|---|---|---|---|" + "---|" * len(G4_THRESHOLDS)]
            for n in g4n:
                for qset, g in rs[n]["g4"].items():
                    L.append(f"| {n} | {qset}{' (passe)' if g['hors'] else ' (bloquée)'} | {g['n']} | {g['median']:.4f} | "
                             + " | ".join(f"{g[str(t)]:.3f}" for t in G4_THRESHOLDS) + " |")
        L += ["", f"Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × {next(iter(rs.values()))['runs']} exécutions :", "",
              "| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |",
              "|---|---|---|---|---|---|---|"]
        for n, s in rs.items():
            cells = [f"{ms(s['latence_s'][st])} / {ms(s['latence_s'][st], 'p50')} / {ms(s['latence_s'][st], 'p95')}"
                     if s["latence_s"][st].get("n") else "—" for st in STAGES]
            cells[-1] = f"**{cells[-1]}**"
            L.append(f"| {n} | " + " | ".join(cells) + " |")

    gens = sorted(d.glob("generation__*.jsonl"))
    if gens:
        L += ["", "## Pipeline complet (recherche + génération)", ""]
        summary["generation"] = {}
        for p in gens:
            g = generation_summary(read_jsonl(p))
            summary["generation"][p.stem] = g
            lat, tok = g["latence_s"], g["jetons"]
            L += [f"### {', '.join(g['generator'])}", "",
                  f"{g['runs']} exécution(s), questions par exécution : {g['n_par_execution']} · "
                  f"nouveaux essais sur quota : {g['nouveaux_essais_quota']}", "",
                  "| Latence (s) | moyenne | p50 | p95 | max |", "|---|---|---|---|---|"]
            for k, lab in (("recherche", "recherche (dont reranker)"), ("reranker", "reranker seul"),
                           ("generation", "génération"),
                           ("generation_hors_attentes_quota", "génération hors attentes de quota"),
                           ("total", "**total**"),
                           ("premier_fragment", "1er fragment affiché, depuis le début de la génération"),
                           ("premier_fragment_depuis_question", "**1er fragment affiché, depuis la question** (hors attentes de quota)")):
                s = lat[k]
                L.append(f"| {lab} | {sec(s)} | {sec(s, 'p50')} | {sec(s, 'p95')} | {sec(s, 'max')} |")
            L += ["", "| Jetons par réponse | moyenne | p50 | p95 |", "|---|---|---|---|"]
            for k, lab in (("prompt_tokens", "entrée (prompt + contexte)"), ("completion_tokens", "sortie (dont réflexion)"),
                           ("reasoning_tokens", "dont réflexion")):
                s = tok[k]
                L.append(f"| {lab} | " + " | ".join("—" if not s.get("n") else f"{s[x]:.0f}" for x in ("mean", "p50", "p95")) + " |")
            if g["serveur"]["server_total_s"].get("n"):
                L.append(f"\nTemps côté serveur Groq : {sec(g['serveur']['server_total_s'])} s en moyenne "
                         f"(dont file d'attente {sec(g['serveur']['queue_s'])} s) ; le reste est le réseau.")
            if g["jetons_par_s"].get("n"):
                L.append(f"\nDébit apparent : {g['jetons_par_s']['mean']:.0f} jetons de sortie/s (latence réseau incluse).")
            qn = g["qualite"]
            L += ["", "| Qualité (moyenne et min–max sur les exécutions) | valeur |", "|---|---|",
                  f"| Précision des citations | {rng(qn['citation_precision'])} |",
                  f"| Précision des citations, élargie (articles complémentaires annotés) | "
                  f"{rng(qn.get('citation_precision_elargie'))} |",
                  f"| Rappel des citations | {rng(qn['citation_recall'])} |",
                  f"| Refus correct, hors périmètre (8) | {rng(qn['refus_correct'])} |",
                  f"| Refus à tort, dans le périmètre (40) | {rng(qn['refus_a_tort'])} |",
                  f"| Recall@5 du contexte fourni | {rng(qn['recall@5_contexte'])} |", ""]
    (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["env", "retrieval", "generation", "report"])
    ap.add_argument("--label", required=True, help="nom de la version mesurée (ex. baseline)")
    ap.add_argument("--index", default="index")
    ap.add_argument("--questions", default=Path("data/eval/questions.json"), type=Path)
    ap.add_argument("--keywords", default=Path("data/eval/keyword_queries.json"), type=Path)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--configs", default=",".join(CONFIGS), help="retrieval : configurations mesurées")
    ap.add_argument("--config", default="dense+bm25+rerank", choices=list(ABLATIONS),
                    help="generation : configuration de recherche")
    ap.add_argument("--generator", default="groq", choices=["groq", "gemini", "qwen", "gguf"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-4bit", action="store_true", help="qwen : poids en fp16 au lieu de NF4")
    ap.add_argument("--k-context", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=700, help="generation : budget de sortie")
    ap.add_argument("--stream", action="store_true", help="generation : streaming (mesure du 1er fragment)")
    ap.add_argument("--robustness", action="store_true", help="retrieval : ajoute les jeux arabe / fautes / multi")
    ap.add_argument("--only-robustness", action="store_true", help="retrieval : uniquement les jeux de robustesse")
    ap.add_argument("--limit", type=int, default=None, help="generation : n premières questions")
    ap.add_argument("--preset", default="optimized", choices=list(PRESETS),
                    help="réglages de recherche : version d'origine ou optimisée")
    ap.add_argument("--set", action="append", metavar="CLÉ=VALEUR",
                    help="surcharge d'un champ de RetrieverConfig (répétable), ex. --set k_rerank=15")
    a = ap.parse_args(argv)
    {"env": cmd_env, "retrieval": cmd_retrieval, "generation": cmd_generation, "report": cmd_report}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
