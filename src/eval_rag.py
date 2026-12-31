"""
Évaluation de bout en bout + ablations -> results/ablations.md

Trois sous-commandes, séparées pour que chaque étape coûteuse soit mise en cache et
rejouable (reproductibilité, quotas d'API) :

  generate  pour chaque configuration de retrieval, répond aux 48 questions avec le
            même générateur -> results/generations/<config>.jsonl  (reprise possible)
  judge     RAGAS sur les réponses en cache -> results/ragas/<config>.jsonl
  report    agrège tout -> results/ablations.md + results/ablations.json
  all       les trois à la suite

Métriques
---------
RAGAS 0.2.15 (LLM juge, à température 0), sur les 40 questions dans le périmètre :
  * faithfulness              — réponses NON refusées seulement (un refus n'a pas
                                d'affirmations à vérifier : score indéfini)
  * answer_relevancy          — toutes : un refus à tort est ainsi pénalisé
  * context_precision         — LLMContextPrecisionWithReference, toutes
  * context_recall            — LLMContextRecall, toutes
  Le disclaimer fixe est retiré avant jugement (affirmation non tirée du contexte,
  identique pour toutes les configurations : il ne ferait que bruiter faithfulness).
Déterministes (sans LLM juge) :
  * refus correct             — part des 8 questions hors périmètre refusées
  * refus à tort              — part des 40 questions du périmètre refusées
  * précision / rappel des citations vs articles attendus (réponses non refusées)
  * Recall@5 / MRR@5 du contexte réellement fourni au générateur (k_context=5)
  * Recall@5 sur le jeu de requêtes par mots-clés (repris de eval_retrieval)

Usage :
  python src/eval_rag.py all --generator auto --judge auto
  python src/eval_rag.py generate --configs dense --limit 3     # test rapide
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import DISCLAIMER, RAGPipeline, SEED, make_generator  # noqa: E402
from retrieve import HybridRetriever, RetrieverConfig  # noqa: E402

ABLATIONS = {
    "dense": RetrieverConfig(use_bm25=False, use_rerank=False),
    "dense+bm25": RetrieverConfig(use_rerank=False),
    "dense+bm25+rerank": RetrieverConfig(),
}
RESULTS = Path("results")
JUDGES = {  # endpoints compatibles OpenAI
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY",
               "gemini-3.8-flash"),   # gemini-2.5-flash : HTTP 404 « no longer available to new users » (01/12/2026)
}
RAGAS_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def load_questions(path: Path) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return ([dict(q, perimetre=True) for q in d["questions"]]
            + [dict(q, perimetre=False) for q in d["hors_perimetre"]])


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- generate --------------------------------------------------------------------
def cmd_generate(a) -> None:
    qs = load_questions(a.questions)
    if a.ids:
        wanted = a.ids.split(",")
        qs = [q for q in qs if q["id"] in wanted]
    if a.limit:
        qs = qs[: a.limit]
    gen = make_generator(a.generator, **({"model": a.model} if a.model else {}))
    rag = RAGPipeline(HybridRetriever(a.index), gen, k_context=a.k_context,
                      min_rerank_score=a.min_rerank_score)
    out_dir = RESULTS / "generations"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in a.configs.split(","):
        path = out_dir / f"{name}.jsonl"
        done = {r["id"] for r in read_jsonl(path) if r.get("generator") == gen.name}
        todo = [q for q in qs if q["id"] not in done]
        print(f"[{name}] {len(done)} en cache, {len(todo)} à générer ({gen.name})", flush=True)
        with open(path, "a", encoding="utf-8") as f:
            for i, q in enumerate(todo, 1):
                r = rag.answer(q["question"], retriever_config=ABLATIONS[name])
                row = {"id": q["id"], "perimetre": q["perimetre"], "categorie": q["categorie"],
                       "type": q["type"], "attendus": q["articles_attendus"],
                       "reference": q["reponse_reference"], "config": name,
                       "generator": gen.name, "generator_info": gen.info(),
                       "k_context": a.k_context, "min_rerank_score": a.min_rerank_score,
                       **{k: v for k, v in asdict(r).items() if k != "question"},
                       "question": q["question"]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  {i}/{len(todo)} {q['id']} refus={r.refusal_reason} cités={r.cited_articles}", flush=True)


# --- judge (RAGAS) ----------------------------------------------------------------
class BGEm3RagasEmbeddings:
    """Embeddings RAGAS adossés au BGE-m3 déjà utilisé pour l'index (multilingue,
    même révision épinglée) — évite une dépendance supplémentaire et un modèle anglais."""

    def __new__(cls, manifest: dict):
        from ragas.embeddings import BaseRagasEmbeddings
        from retrieve import load_embedder

        class _E(BaseRagasEmbeddings):
            def __init__(self):
                super().__init__()
                d = manifest["dense"]
                self.model = load_embedder(d["model"], d["revision"])

            def embed_documents(self, texts):
                return self.model.encode(list(texts), normalize_embeddings=True).tolist()

            def embed_query(self, text):
                return self.embed_documents([text])[0]

            async def aembed_documents(self, texts):
                return self.embed_documents(texts)

            async def aembed_query(self, text):
                return self.embed_query(text)

        return _E()


def make_judge(kind: str, model: str | None):
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig

    if kind == "auto":
        # Gemini d'abord : le générateur par défaut est Groq, on évite qu'un modèle se juge lui-même
        kind = next((k for k in ("gemini", "groq") if os.environ.get(JUDGES[k][1])), None)
        if kind is None:
            raise SystemExit("Aucun juge : définir GEMINI_API_KEY ou GROQ_API_KEY.")
    base, env, default = JUDGES[kind]
    key = os.environ.get(env) or (os.environ.get("GOOGLE_API_KEY") if kind == "gemini" else None)
    if not key:
        raise SystemExit(f"{env} non défini")
    # même surcharge que les générateurs : GROQ_MODEL / GEMINI_MODEL (modèles retirés)
    model = model or os.environ.get(f"{kind.upper()}_MODEL") or default
    kw = dict(model=model, base_url=base, api_key=key, temperature=0, max_retries=6, timeout=120)
    if kind == "groq":
        # L'endpoint compatible OpenAI de Gemini REJETTE « seed » (HTTP 400 « Unknown name "seed" »,
        # constaté le 01/12/2026 : toutes les requêtes RAGAS échouaient). Groq l'accepte.
        kw["seed"] = SEED
    llm = ChatOpenAI(**kw)
    rc = RunConfig(timeout=180, max_retries=10, max_wait=60, max_workers=2, seed=SEED)
    return LangchainLLMWrapper(llm, run_config=rc), rc, f"{kind}:{model}"


def preflight(llm) -> None:
    """Un appel réel avant de lancer RAGAS : RAGAS absorbe les exceptions (raise_exceptions=False)
    et rendrait des scores vides sans alerte si le juge était mal configuré."""
    try:
        llm.langchain_llm.invoke("Réponds uniquement par le mot OK.")
    except Exception as e:  # noqa: BLE001 — on veut le message exact de l'API
        raise SystemExit(f"Juge inutilisable (appel test échoué) : {e}") from e


def strip_disclaimer(text: str) -> str:
    return text.replace(DISCLAIMER, "").strip()


def expected_metrics(row: dict) -> list[str]:
    """faithfulness n'a pas de sens pour un refus (aucune affirmation à vérifier)."""
    return RAGAS_METRICS if not row["refused"] else RAGAS_METRICS[1:]


def judge_batch(rows: list[dict], llm, emb, rc) -> dict[str, dict]:
    """Note un lot de questions avec RAGAS -> {id: {métrique: score | None}}."""
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import (Faithfulness, LLMContextPrecisionWithReference,
                               LLMContextRecall, ResponseRelevancy)

    samples = [{"user_input": r["question"], "response": strip_disclaimer(r["answer"]),
                "retrieved_contexts": r["contexts"], "reference": r["reference"]} for r in rows]
    out: dict[str, dict] = {r["id"]: {} for r in rows}
    answered = [i for i, r in enumerate(rows) if not r["refused"]]
    if answered:                                   # faithfulness : réponses non refusées seulement
        res = evaluate(EvaluationDataset.from_list([samples[i] for i in answered]),
                       metrics=[Faithfulness()], llm=llm, run_config=rc,
                       show_progress=False, raise_exceptions=False)
        for i, v in zip(answered, res.to_pandas()["faithfulness"]):
            out[rows[i]["id"]]["faithfulness"] = None if _nan(v) else float(v)
    res = evaluate(EvaluationDataset.from_list(samples),
                   metrics=[ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()],
                   llm=llm, embeddings=emb, run_config=rc, show_progress=False, raise_exceptions=False)
    df = res.to_pandas()
    colmap = {"answer_relevancy": "answer_relevancy",
              "llm_context_precision_with_reference": "context_precision",
              "context_recall": "context_recall"}
    for i, r in enumerate(rows):
        for col, key in colmap.items():
            v = df[col].iloc[i]
            out[r["id"]][key] = None if _nan(v) else float(v)
    return out


def cmd_judge(a) -> None:
    """Jugement RAGAS par petits lots, enregistrés au fur et à mesure : un quota épuisé ou une
    coupure ne fait perdre que le lot en cours ; une relance ne rejuge que les scores manquants."""
    llm, rc, judge_name = make_judge(a.judge, a.judge_model)
    preflight(llm)
    manifest = json.loads((Path(a.index) / "manifest.json").read_text(encoding="utf-8"))
    emb = BGEm3RagasEmbeddings(manifest)
    out_dir = RESULTS / "ragas"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in a.configs.split(","):
        rows = [r for r in read_jsonl(RESULTS / "generations" / f"{name}.jsonl") if r["perimetre"]]
        if not rows:
            print(f"[{name}] aucune génération en cache — lancer `generate` d'abord")
            continue
        gens = {r["generator"] for r in rows}
        if len(gens) > 1:
            raise SystemExit(f"[{name}] plusieurs générateurs dans le cache : {gens}")
        path = out_dir / f"{name}.jsonl"
        prev = {d["id"]: d for d in read_jsonl(path) if d.get("judge") == judge_name}

        def missing(r):
            d = prev.get(r["id"], {})
            return [k for k in expected_metrics(r) if d.get(k) is None]

        todo = [r for r in rows if a.force or missing(r)]
        if not todo:
            print(f"[{name}] déjà jugé entièrement ({len(rows)} questions) — ignoré (--force pour rejuger)")
            continue
        print(f"[{name}] {len(rows) - len(todo)} déjà jugées, {len(todo)} à juger par {judge_name}",
              flush=True)
        t0 = time.time()
        for start in range(0, len(todo), a.judge_batch):
            batch = todo[start:start + a.judge_batch]
            got = judge_batch(batch, llm, emb, rc)
            n_ok = 0
            for r in batch:
                d = prev.setdefault(r["id"], {"id": r["id"], "config": name, "judge": judge_name,
                                              "generator": r["generator"]})
                for k, v in got[r["id"]].items():
                    if v is not None or d.get(k) is None:
                        d[k] = v
                n_ok += sum(d.get(k) is not None for k in expected_metrics(r))
            with open(path, "w", encoding="utf-8") as f:          # sauvegarde après chaque lot
                for r in rows:
                    if r["id"] in prev:
                        f.write(json.dumps(prev[r["id"]], ensure_ascii=False) + "\n")
            print(f"  lot {start // a.judge_batch + 1} : {min(start + a.judge_batch, len(todo))}/{len(todo)}"
                  f" questions, {n_ok} scores obtenus ({time.time() - t0:.0f}s)", flush=True)
            if n_ok == 0:
                raise SystemExit(f"[{name}] lot entièrement en échec (quota du juge épuisé ?). Les lots "
                                 "précédents sont enregistrés : relancer `judge` plus tard pour reprendre.")
        left = sum(bool(missing(r)) for r in rows)
        print(f"[{name}] terminé : {len(rows) - left}/{len(rows)} questions complètes", flush=True)


def _nan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


# --- report -----------------------------------------------------------------------
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return (round(mean(xs), 3), len(xs)) if xs else (None, 0)


def config_metrics(name: str) -> dict | None:
    gen = read_jsonl(RESULTS / "generations" / f"{name}.jsonl")
    if not gen:
        return None
    m = generation_metrics(gen)

    rag = read_jsonl(RESULTS / "ragas" / f"{name}.jsonl")
    m["judge"] = sorted({r["judge"] for r in rag})
    for k in RAGAS_METRICS:
        m[k] = _mean([r.get(k) for r in rag]) if rag else (None, 0)

    kw = RESULTS / "retrieval_keywords_eval.json"
    if kw.exists():
        c = json.loads(kw.read_text(encoding="utf-8"))["configs"].get(name)
        m["recall@5_motscles"] = c["global"]["recall@5"] if c else None
    return m


def complementary_citations(path: Path | None = None) -> dict[str, set[int]]:
    """Articles complémentaires acceptés par question (data/eval/citations_complementaires.json),
    pour la précision « élargie ». Annotés après observation des réponses : la précision stricte
    (articles_attendus seuls) reste la métrique de référence."""
    p = path or Path(__file__).resolve().parents[1] / "data/eval/citations_complementaires.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {q: {int(a) for a in arts} for q, arts in d["acceptes"].items()}


def generation_metrics(gen: list[dict]) -> dict:
    """Métriques sans juge (citations, refus, latence) sur des lignes de génération ;
    partagé avec benchmark.py pour que les deux rapports calculent exactement la même chose."""
    inq = [r for r in gen if r["perimetre"]]
    outq = [r for r in gen if not r["perimetre"]]
    answered = [r for r in inq if not r["refused"]]
    m: dict = {"n_in": len(inq), "n_out": len(outq), "generator": sorted({r["generator"] for r in gen})}

    def rec5(r):
        return len(set(r["attendus"]) & set(r["context_articles"][:5])) / len(set(r["attendus"]))

    def mrr5(r):
        return next((1 / i for i, n in enumerate(r["context_articles"][:5], 1) if n in r["attendus"]), 0.0)

    m["recall@5_contexte"] = round(mean(map(rec5, inq)), 3) if inq else None
    m["mrr@5_contexte"] = round(mean(map(mrr5, inq)), 3) if inq else None
    m["refus_correct"] = (round(mean(r["refused"] for r in outq), 3), len(outq)) if outq else (None, 0)
    m["refus_a_tort"] = (round(mean(r["refused"] for r in inq), 3), len(inq)) if inq else (None, 0)
    cp = [len(set(r["cited_articles"]) & set(r["attendus"])) / len(r["cited_articles"])
          for r in answered if r["cited_articles"]]
    cr = [len(set(r["cited_articles"]) & set(r["attendus"])) / len(set(r["attendus"])) for r in answered]
    m["citation_precision"] = (round(mean(cp), 3), len(cp)) if cp else (None, 0)
    extra = complementary_citations()
    cpe = [len(set(r["cited_articles"]) & (set(r["attendus"]) | extra.get(r["id"], set())))
           / len(r["cited_articles"]) for r in answered if r["cited_articles"]]
    m["citation_precision_elargie"] = (round(mean(cpe), 3), len(cpe)) if cpe else (None, 0)
    m["citation_recall"] = (round(mean(cr), 3), len(cr)) if cr else (None, 0)
    reasons: dict = {}
    for r in gen:
        if r["refused"]:
            key = ("hors" if not r["perimetre"] else "dans") + ":" + r["refusal_reason"]
            reasons[key] = reasons.get(key, 0) + 1
    m["motifs_refus"] = reasons
    m["latence_s"] = round(mean(r["timings"]["retrieval_s"] + r["timings"]["generation_s"] for r in gen), 1)
    return m


def fmt(v, expected: int | None = None) -> str:
    """Valeur à 3 décimales ; pour une moyenne calculée sur moins de questions que prévu
    (quota du juge épuisé, erreurs), l'effectif est affiché : « 0.812 (n=31) »."""
    if isinstance(v, tuple):
        val, n = v
        if val is None:
            return "—"
        return f"{val:.3f}" + (f" (n={n})" if expected is not None and n < expected else "")
    return "—" if v is None else (f"{v:.3f}" if isinstance(v, float) and v <= 1 else str(v))


def cmd_report(a) -> None:
    allm = {n: config_metrics(n) for n in ABLATIONS}
    allm = {k: v for k, v in allm.items() if v}
    if not allm:
        raise SystemExit("aucune génération en cache")
    first = next(iter(allm.values()))
    ni, no = first["n_in"], first["n_out"]
    rows = [
        (f"Recall@5 — contexte fourni ({ni} questions)", "recall@5_contexte"),
        ("MRR@5 — contexte fourni", "mrr@5_contexte"),
        ("Recall@5 — requêtes mots-clés (22, eval_retrieval)", "recall@5_motscles"),
        ("RAGAS faithfulness ¹", "faithfulness"),
        ("RAGAS answer relevancy", "answer_relevancy"),
        ("RAGAS context precision", "context_precision"),
        ("RAGAS context recall", "context_recall"),
        ("Précision des citations ²", "citation_precision"),
        ("Précision des citations, élargie ³", "citation_precision_elargie"),
        ("Rappel des citations ²", "citation_recall"),
        (f"Refus correct — hors périmètre ({no}) ↑", "refus_correct"),
        (f"Refus à tort — dans le périmètre ({ni}) ↓", "refus_a_tort"),
        ("Latence moyenne (s/question)", "latence_s"),
    ]
    names = list(allm)
    L = ["# Ablations — dense / dense+BM25 / dense+BM25+reranker\n",
         f"Généré le {datetime.now(timezone.utc).isoformat(timespec='seconds')} par `src/eval_rag.py report`. "
         "Tous les chiffres proviennent des fichiers `results/generations/*.jsonl` et `results/ragas/*.jsonl` ; "
         "aucun n'est estimé.\n",
         f"- Générateur : {', '.join(first['generator'])} (température 0, seed {SEED}), k_context = 5",
         f"- Juge RAGAS : {', '.join(first['judge']) or '**non exécuté**'} (température 0)",
         f"- Questions : {first['n_in']} dans le périmètre, {first['n_out']} hors périmètre\n",
         "| Métrique | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, key in rows:
        exp = ni if key in RAGAS_METRICS[1:] else None     # faithfulness : n variable par nature
        L.append(f"| {label} | " + " | ".join(fmt(allm[n].get(key), exp) for n in names) + " |")
    L += ["", "¹ calculée sur les réponses non refusées ; n par configuration : "
          + ", ".join(f"{n} = {allm[n]['faithfulness'][1]}" for n in names) + ".",
          "² sur les réponses non refusées, par rapport aux articles attendus du jeu d'évaluation ; "
          "une citation d'un article pertinent mais non listé compte comme erreur (borne basse).",
          "³ comme ², en acceptant aussi les articles complémentaires de "
          "data/eval/citations_complementaires.json (annotés après observation des réponses, règle "
          "et justification par article dans le fichier ; biais possible en faveur du système).",
          "", "## Motifs de refus", "",
          "| Configuration | " + " | ".join(sorted({k for m in allm.values() for k in m['motifs_refus']})) + " |"]
    keys = sorted({k for m in allm.values() for k in m["motifs_refus"]})
    L.append("|---|" + "---|" * len(keys))
    for n in names:
        L.append(f"| {n} | " + " | ".join(str(allm[n]["motifs_refus"].get(k, 0)) for k in keys) + " |")
    L += ["", "## Limites de cette évaluation", "",
          "- 40 + 8 questions rédigées par l'auteur du système : un écart d'une question vaut 0,025 "
          "sur une métrique moyenne ; les différences inférieures sont du bruit.",
          "- Le juge RAGAS est un LLM : ses scores ne sont pas strictement reproductibles d'un appel à "
          "l'autre, même à température 0 ; les prompts RAGAS sont en anglais pour un corpus en français.",
          "- Si le juge et le générateur sont le même modèle, un biais d'auto-préférence est possible."]
    def model_of(name: str) -> str:            # "groq:llama-3.3-70b" -> "llama-3.3-70b"
        return name.split(":", 1)[-1].lower()
    if any({model_of(j) for j in m["judge"]} & {model_of(g) for g in m["generator"]}
           for m in allm.values()):
        L.append("- **Attention : ici le juge et le générateur partagent le même modèle.**")
    (RESULTS / "ablations.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (RESULTS / "ablations.json").write_text(json.dumps({
        "metrics": allm, "python": platform.python_version()}, ensure_ascii=False, indent=1,
        default=list), encoding="utf-8")
    print("\n".join(L))


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # console Windows (cp1252) : « ↑ », « ↓ » du rapport
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "judge", "report", "all"])
    ap.add_argument("--questions", default="data/eval/questions.json", type=Path)
    ap.add_argument("--index", default="index")
    ap.add_argument("--configs", default=",".join(ABLATIONS))
    ap.add_argument("--generator", default="auto", choices=["auto", "groq", "gemini", "qwen"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--judge", default="auto", choices=["auto", "groq", "gemini"])
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--k-context", type=int, default=5)
    ap.add_argument("--min-rerank-score", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None, help="n premières questions (test)")
    ap.add_argument("--ids", default=None, help="sous-ensemble de questions, ex. q12,h04")
    ap.add_argument("--force", action="store_true", help="judge : rejuger les configurations déjà jugées")
    ap.add_argument("--judge-batch", type=int, default=8, help="judge : questions par lot enregistré")
    ap.add_argument("--results", default="results", type=Path,
                    help="dossier de sortie (ex. results_smoke pour un test)")
    a = ap.parse_args(argv)
    global RESULTS
    RESULTS = a.results
    if a.cmd in ("generate", "all"):
        cmd_generate(a)
    if a.cmd in ("judge", "all"):
        cmd_judge(a)
    if a.cmd in ("report", "all"):
        cmd_report(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
