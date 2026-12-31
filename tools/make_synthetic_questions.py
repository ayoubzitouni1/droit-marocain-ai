"""Questions synthétiques pour le fine-tuning de la recherche (encodeur + reranker).

Pour chaque passage de l'index (index/chunks.jsonl), un LLM local (Qwen2.5-7B-Instruct GGUF,
llama.cpp, sans quota d'API) écrit des questions auxquelles CE passage répond :
2 formulées comme un juriste, 2 en langage familier (registre oral, tournures courtes).

Garde-fous contre la fuite des données d'évaluation :
- toute question synthétique trop proche (cosinus bge-m3 >= --max-sim) d'une question de
  N'IMPORTE QUEL jeu d'évaluation (40 questions, hors périmètre, mots-clés, fautes, multi,
  familier, arabe) est supprimée ;
- les questions qui citent un numéro d'article sont supprimées (pas de raccourci lexical) ;
- 10 % des passages (tirés avec la graine) sont réservés à la validation : leurs questions ne
  servent jamais à l'entraînement.
Le corpus n'est jamais modifié.

    python tools/make_synthetic_questions.py --out data/train/synthetic.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SEED = 42
PROMPT = """Voici un passage du Code du travail marocain (loi 65-99).

PASSAGE :
{text}

Écris 4 questions en français auxquelles CE passage répond directement :
- "formelle_1" et "formelle_2" : formulées comme le ferait un juriste ou un responsable RH ;
- "familiere_1" et "familiere_2" : formulées comme un salarié qui parle à un ami (langage oral,
  mots simples ou familiers comme « boulot », « patron », « virer », phrase courte, sans jargon).
Règles : ne cite jamais de numéro d'article ; ne recopie pas de phrase du passage ; chaque question
doit avoir une réponse dans le passage ; les 4 questions doivent être différentes.
Réponds uniquement avec un objet JSON ayant exactement ces 4 clés."""

EVAL_FILES = ["data/eval/questions.json", "data/eval/keyword_queries.json",
              "data/eval/robustesse/questions_fautes.json", "data/eval/robustesse/questions_multi.json",
              "data/eval/robustesse/questions_familieres.json", "data/eval/robustesse/questions_ar.json"]
_ART = re.compile(r"\bart(icle)?s?\.?\s*\d", re.IGNORECASE)


def eval_questions() -> list[str]:
    out = []
    for f in EVAL_FILES:
        d = json.loads((ROOT / f).read_text(encoding="utf-8"))
        for k in ("questions", "hors_perimetre"):
            for q in d.get(k, []):
                out.append(q["question"])
                if q.get("question_source"):
                    out.append(q["question_source"])
    return out


def generate(chunks: list[dict], model: str, quant: str, out_raw: Path, max_chars: int) -> None:
    from huggingface_hub import snapshot_download
    from llama_cpp import Llama
    d = snapshot_download(model, allow_patterns=[f"*{quant}*.gguf"])
    first = sorted(Path(d).glob(f"*{quant}*.gguf"))[0]
    llm = Llama(model_path=str(first), n_ctx=4096, n_gpu_layers=-1, seed=SEED, verbose=False)
    done = set()
    if out_raw.exists():
        done = {json.loads(line)["chunk_id"] for line in out_raw.read_text(encoding="utf-8").splitlines() if line}
    todo = [c for c in chunks if c["id"] not in done]
    print(f"{len(done)} passages déjà faits, {len(todo)} à faire", flush=True)
    t0 = time.perf_counter()
    with open(out_raw, "a", encoding="utf-8") as f:
        for i, c in enumerate(todo, 1):
            msg = [{"role": "user", "content": PROMPT.format(text=c["text"][:max_chars])}]
            try:
                r = llm.create_chat_completion(messages=msg, temperature=0.7, top_p=0.9, max_tokens=300,
                                               response_format={"type": "json_object"}, seed=SEED + i)
                obj = json.loads(r["choices"][0]["message"]["content"])
            except Exception as e:  # sortie JSON invalide : passage ignoré, noté
                obj = {"erreur": f"{type(e).__name__}: {str(e)[:120]}"}
            f.write(json.dumps({"chunk_id": c["id"], "article": c["numero_article"], "sortie": obj},
                               ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                el = time.perf_counter() - t0
                print(f"  {i}/{len(todo)} · {el / i:.1f} s/passage · reste ~{el / i * (len(todo) - i) / 60:.0f} min",
                      flush=True)


def build(chunks: list[dict], raw: Path, out: Path, max_sim: float) -> dict:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    rows = []
    for line in raw.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        for k, q in (r["sortie"] or {}).items():
            if not isinstance(q, str) or k == "erreur":
                continue
            q = " ".join(q.split())
            if 10 <= len(q) <= 300 and not _ART.search(q):
                rows.append({"chunk_id": r["chunk_id"], "article": r["article"],
                             "style": "familier" if k.startswith("famil") else "formel", "question": q})
    n_raw = len(rows)
    # dédoublonnage exact
    seen, uniq = set(), []
    for r in rows:
        key = r["question"].lower()
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    rows = uniq
    # fuite des données d'évaluation : similarité avec TOUTES les questions d'évaluation
    enc = SentenceTransformer("BAAI/bge-m3")
    ev = enc.encode(eval_questions(), normalize_embeddings=True, batch_size=32)
    sy = enc.encode([r["question"] for r in rows], normalize_embeddings=True, batch_size=32)
    sim = (sy @ ev.T).max(axis=1)
    kept = [dict(r, max_sim_eval=round(float(s), 4)) for r, s in zip(rows, sim) if s < max_sim]
    # validation : 10 % des passages, tirés avec la graine
    ids = sorted({c["id"] for c in chunks})
    random.Random(SEED).shuffle(ids)
    val_ids = set(ids[: len(ids) // 10])
    for r in kept:
        r["split"] = "val" if r["chunk_id"] in val_ids else "train"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"questions_brutes": n_raw, "apres_dedoublonnage": len(rows),
             "retirees_proches_eval": len(rows) - len(kept), "seuil_similarite": max_sim,
             "gardees": len(kept), "train": sum(r["split"] == "train" for r in kept),
             "val": sum(r["split"] == "val" for r in kept),
             "familieres": sum(r["style"] == "familier" for r in kept),
             "passages_couverts": len({r["chunk_id"] for r in kept}), "passages": len(chunks),
             "similarite_max_gardee": round(float(np.max([r["max_sim_eval"] for r in kept])), 4)}
    (out.with_suffix(".stats.json")).write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", default="index/chunks.jsonl", type=Path)
    ap.add_argument("--out", default="data/train/synthetic.jsonl", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-GGUF")
    ap.add_argument("--quant", default="q4_k_m")
    ap.add_argument("--max-chars", type=int, default=1800)
    ap.add_argument("--max-sim", type=float, default=0.85,
                    help="similarité cosinus maximale avec une question d'évaluation")
    ap.add_argument("--limit", type=int, default=None, help="n premiers passages (essai)")
    ap.add_argument("--skip-generation", action="store_true", help="refait seulement le filtrage")
    a = ap.parse_args()
    chunks = [json.loads(line) for line in a.chunks.read_text(encoding="utf-8").splitlines() if line]
    chunks = [c for c in chunks if len(c.get("body", c["text"]).strip()) > 40]   # articles abrogés, vides
    if a.limit:
        chunks = chunks[: a.limit]
    raw = a.out.with_suffix(".raw.jsonl")
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not a.skip_generation:
        generate(chunks, a.model, a.quant, raw, a.max_chars)
    print(json.dumps(build(chunks, raw, a.out, a.max_sim), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
