"""
Indexation : articles.json -> chunks -> (1) ChromaDB persisté (embeddings BGE-m3)
                                     -> (2) index BM25 sérialisé (rank_bm25)

Découpage
---------
L'unité est l'ARTICLE (jamais une fenêtre de N caractères). Un article dont le
corps dépasse MAX_CHUNK_CHARS est sous-découpé aux frontières de paragraphes
(puis de phrases si un paragraphe seul dépasse la limite) ; chaque sous-chunk
reprend l'en-tête complet de l'article :

    Code du travail (loi 65-99) — Livre II > Titre III > Chapitre IV > Section IV
    Article 256 (partie 2/3)

Pourquoi 1 500 caractères ? Ce n'est pas une contrainte de BGE-m3 (8 192 jetons),
mais du reranker : bge-reranker-v2-m3 est utilisé avec max_length=512 jetons pour
(requête + passage). 1 500 caractères de français juridique ≈ 400-450 jetons
XLM-R, ce qui laisse la place à la requête sans tronquer le passage. Sur le corpus,
12 articles sur 589 dépassent ce seuil.

L'en-tête fait partie du texte embarqué ET indexé en BM25 : il apporte le contexte
hiérarchique (« Du congé annuel payé ») aux sous-chunks qui ne le répètent pas.

Article abrogé : il est indexé avec la mention de son abrogation (texte de la note),
pour que « que dit l'article 256 ? » retrouve « abrogé » plutôt que rien.

Sorties (dossier --out, par défaut index/) :
    chunks.jsonl         un chunk par ligne (texte, en-tête, métadonnées)
    chroma/              base ChromaDB persistée, collection `code_travail`
    bm25.pkl             {"bm25": BM25Okapi, "ids": [...], "stem": bool}
    manifest.json        versions, empreintes, paramètres -> reproductibilité

Usage :
    python src/index.py                       # tout
    python src/index.py --skip-dense          # chunks + BM25 seulement (sans GPU)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_utils import document_tokens  # noqa: E402

SEED = 42
MAX_CHUNK_CHARS = 1500
EMBED_MODEL = "BAAI/bge-m3"
COLLECTION = "code_travail"
# HNSW : les valeurs par défaut de Chroma (search_ef=10) ne retrouvaient que 40 % des
# 5 vrais plus proches voisins sur certaines requêtes (mesuré contre une recherche
# exacte, cf. README). Sur 604 vecteurs, des valeurs élevées ne coûtent rien.
# hnsw:num_threads=1 : construction mono-thread, donc graphe identique d'une exécution à l'autre.
# En multi-thread, les voisins éloignés (rangs 11-50) variaient entre deux reconstructions, ce qui
# changeait les résultats de la fusion RRF (constaté sur Kaggle le 01/12/2026 : Recall@5 mots-clés
# dense+bm25 = 0,659 au lieu de 0,705), sans effet sur le top 10 du dense.
HNSW_PARAMS = {"hnsw:space": "cosine", "hnsw:construction_ef": 200,
               "hnsw:search_ef": 200, "hnsw:M": 32, "hnsw:num_threads": 1}
LEVEL_LABELS = [("livre", "Livre"), ("titre", "Titre"), ("chapitre", "Chapitre"),
                ("section", "Section"), ("sous_section", "Sous-section")]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --- Chunking --------------------------------------------------------------------
def hierarchy_path(a: dict) -> str:
    return " > ".join(f"{lab} {a[k]['numero']}" for k, lab in LEVEL_LABELS if a.get(k))


def hierarchy_labels(a: dict) -> str:
    """Intitulés textuels (« Du congé annuel payé ») : utiles au lexical et au dense."""
    return " ; ".join(a[k]["intitule"] for k, _ in LEVEL_LABELS if a.get(k) and a[k]["intitule"])


def make_header(a: dict, part: int, n_parts: int) -> str:
    suffix = f" (partie {part}/{n_parts})" if n_parts > 1 else ""
    lines = [f"Code du travail (loi 65-99) — {hierarchy_path(a)}"]
    labels = hierarchy_labels(a)
    if labels:
        lines.append(labels)
    lines.append(f"{a['intitule']}{suffix}")
    return "\n".join(lines)


def _split_long_paragraph(par: str, limit: int) -> list[str]:
    sentences = re.split(r"(?<=[.;:])\s+", par)
    out, cur = [], ""
    for s in sentences:
        if cur and len(cur) + 1 + len(s) > limit:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def split_body(body: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Regroupe les paragraphes en blocs <= limit, sans jamais couper un paragraphe
    sauf s'il dépasse seul la limite (on coupe alors entre phrases)."""
    if len(body) <= limit:
        return [body]
    pars: list[str] = []
    for p in body.split("\n"):
        pars.extend(_split_long_paragraph(p, limit) if len(p) > limit else [p])
    parts, cur = [], ""
    for p in pars:
        if cur and len(cur) + 1 + len(p) > limit:
            parts.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        parts.append(cur)
    return parts


def build_chunks(articles: list[dict], limit: int = MAX_CHUNK_CHARS) -> list[dict]:
    chunks = []
    for a in articles:
        body = a["texte"]
        if a["statut"] == "abrogé":
            note = " ".join(n["texte"] for n in a["notes"]) or "Article abrogé."
            body = f"[Article abrogé] {note}"
        parts = split_body(body, limit)
        for i, part in enumerate(parts, start=1):
            header = make_header(a, i, len(parts))
            chunks.append({
                "id": f"art-{a['numero_article']}" + (f"-p{i}" if len(parts) > 1 else ""),
                "numero_article": a["numero_article"],
                "chunk_index": i,
                "n_chunks": len(parts),
                "header": header,
                "body": part,
                "text": f"{header}\n\n{part}",          # ce qui est embarqué / indexé
                "livre": a["livre"]["numero"] if a["livre"] else "",
                "livre_intitule": a["livre"]["intitule"] if a["livre"] else "",
                "titre": a["titre"]["numero"] if a["titre"] else "",
                "titre_intitule": a["titre"]["intitule"] if a["titre"] else "",
                "chapitre": a["chapitre"]["numero"] if a["chapitre"] else "",
                "chapitre_intitule": a["chapitre"]["intitule"] if a["chapitre"] else "",
                "section": a["section"]["numero"] if a["section"] else "",
                "section_intitule": a["section"]["intitule"] if a["section"] else "",
                "version_du_texte": a["version_du_texte"],
                "statut": a["statut"],
                "page_debut": a["page_debut"],
                "page_fin": a["page_fin"],
            })
    return chunks


# --- BM25 ------------------------------------------------------------------------
def build_bm25(chunks: list[dict], stem: bool = True) -> dict:
    corpus = [document_tokens(c["text"], c["numero_article"], stem=stem) for c in chunks]
    return {"bm25": BM25Okapi(corpus), "ids": [c["id"] for c in chunks], "stem": stem}


# --- Dense (BGE-m3 + ChromaDB) ---------------------------------------------------
def embed_texts(texts: list[str], model_name: str, revision: str | None,
                batch_size: int, max_seq_length: int):
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device, revision=revision,
                                model_kwargs={"torch_dtype": torch.float16} if device == "cuda" else {})
    model.max_seq_length = max_seq_length
    t0 = time.time()
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True)
    return emb.astype(np.float32), device, time.time() - t0


def resolved_revision(model_name: str, revision: str | None) -> str | None:
    try:
        from huggingface_hub import model_info
        return model_info(model_name, revision=revision).sha
    except Exception:  # hors-ligne : on garde ce qui a été demandé
        return revision


def build_chroma(chunks: list[dict], emb: np.ndarray, persist_dir: Path, meta: dict) -> int:
    import chromadb

    client = chromadb.PersistentClient(
        path=str(persist_dir), settings=chromadb.config.Settings(anonymized_telemetry=False))
    try:
        client.delete_collection(COLLECTION)          # reconstruction idempotente
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={**HNSW_PARAMS, **meta})
    keys = [k for k in chunks[0] if k not in ("id", "text", "header", "body")]
    B = min(256, client.get_max_batch_size())   # limite dépendante de la plateforme (166 sous Windows)
    for i in range(0, len(chunks), B):
        batch = chunks[i:i + B]
        col.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=emb[i:i + B].tolist(),
            metadatas=[{k: c[k] for k in keys} for c in batch],
        )
    return col.count()


def chunks_digest(chunks: list[dict]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c["id"].encode() + b"\0" + c["text"].encode("utf-8") + b"\0")
    return h.hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--articles", default="data/processed/articles.json", type=Path)
    ap.add_argument("--out", default="index", type=Path)
    ap.add_argument("--max-chars", default=MAX_CHUNK_CHARS, type=int)
    ap.add_argument("--model", default=EMBED_MODEL)
    ap.add_argument("--revision", default=None, help="commit HF du modèle (reproductibilité)")
    ap.add_argument("--batch-size", default=16, type=int)
    ap.add_argument("--max-seq-length", default=1024, type=int)
    ap.add_argument("--no-stem", action="store_true", help="BM25 sans racinisation")
    ap.add_argument("--skip-dense", action="store_true", help="ne construit pas Chroma")
    ap.add_argument("--reuse-embeddings", action="store_true",
                    help="recharge index/embeddings.npy au lieu de ré-encoder (mêmes chunks requis)")
    args = ap.parse_args(argv)

    set_seed()
    args.out.mkdir(parents=True, exist_ok=True)
    articles = json.loads(args.articles.read_text(encoding="utf-8"))["articles"]

    chunks = build_chunks(articles, args.max_chars)
    with open(args.out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    split = sorted({c["numero_article"] for c in chunks if c["n_chunks"] > 1})
    print(f"{len(articles)} articles -> {len(chunks)} chunks "
          f"({len(split)} articles sous-découpés : {split})")

    bm25 = build_bm25(chunks, stem=not args.no_stem)
    with open(args.out / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print(f"BM25 : {len(bm25['ids'])} documents, vocabulaire {len(bm25['bm25'].idf)} jetons")

    manifest = {
        "seed": SEED,
        "articles_sha256": sha256(args.articles),
        "n_articles": len(articles),
        "n_chunks": len(chunks),
        "chunks_sha256": chunks_digest(chunks),
        "max_chunk_chars": args.max_chars,
        "articles_split": split,
        "bm25": {"impl": "rank_bm25.BM25Okapi", "k1": 1.5, "b": 0.75, "stem": not args.no_stem},
        "python": platform.python_version(),
    }

    if not args.skip_dense:
        prev = json.loads((args.out / "manifest.json").read_text(encoding="utf-8")) \
            if (args.out / "manifest.json").exists() else {}
        emb_path = args.out / "embeddings.npy"
        if args.reuse_embeddings:
            pd = prev.get("dense", {})
            if (prev.get("chunks_sha256") != chunks_digest(chunks)
                    or pd.get("model") != args.model or not emb_path.exists()):
                raise SystemExit("--reuse-embeddings : chunks ou modèle différents, ré-encodage requis")
            emb = np.load(emb_path)
            rev, device, secs = pd["revision"], pd["device"], pd["encode_seconds"]
            print("embeddings réutilisés depuis", emb_path)
        else:
            rev = resolved_revision(args.model, args.revision)
            emb, device, secs = embed_texts([c["text"] for c in chunks], args.model, rev,
                                            args.batch_size, args.max_seq_length)
            np.save(emb_path, emb)
        n = build_chroma(chunks, emb, args.out / "chroma",
                         {"embed_model": args.model, "embed_revision": rev or "unknown"})
        import chromadb, sentence_transformers, torch
        manifest["dense"] = {
            "model": args.model, "revision": rev, "dim": int(emb.shape[1]),
            "normalized": True, "hnsw": HNSW_PARAMS, "max_seq_length": args.max_seq_length,
            "device": device, "dtype": "float16" if device == "cuda" else "float32",
            "encode_seconds": round(secs, 1), "chroma_count": n,
            "versions": {"chromadb": chromadb.__version__, "torch": torch.__version__,
                         "sentence_transformers": sentence_transformers.__version__},
        }
        print(f"Chroma : {n} vecteurs dim {emb.shape[1]} ({device}, {secs:.0f}s)")

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
