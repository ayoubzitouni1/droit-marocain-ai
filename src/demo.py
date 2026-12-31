"""
Démonstrations rapides appelées par les notebooks. Elles tournent dans l'environnement
isolé du projet (Python 3.10, versions épinglées), pas dans le noyau du notebook, dont la
version de Python (3.12-3.13 sur Colab/Kaggle) est incompatible avec certaines dépendances.

    python src/demo.py dense        # contrôle de l'index dense seul (ChromaDB + BGE-m3)
    python src/demo.py retrieval    # top 5 articles par configuration (ablations)
    python src/demo.py stages       # rangs par étape pour « article 35 »
    python src/demo.py generation   # 3 questions de bout en bout (générateur auto)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def dense() -> None:
    import chromadb
    import torch
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer

    m = json.loads(Path("index/manifest.json").read_text(encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(m["dense"]["model"], device=dev, revision=m["dense"]["revision"],
                                model_kwargs={"torch_dtype": torch.float16} if dev == "cuda" else {})
    col = chromadb.PersistentClient(path="index/chroma", settings=Settings(anonymized_telemetry=False)
                                    ).get_collection("code_travail")
    print("vecteurs :", col.count(), "| métadonnées :", col.metadata)
    for q in ["Quel est l'âge minimum d'admission au travail ?",
              "Combien d'heures de salaire par année d'ancienneté pour l'indemnité de licenciement ?",
              "article 35"]:
        e = model.encode([q], normalize_embeddings=True).tolist()
        print(q, "->", col.query(query_embeddings=e, n_results=5)["ids"][0])


def retrieval() -> None:
    from retrieve import HybridRetriever, RetrieverConfig

    r = HybridRetriever("index")
    configs = {
        "dense": RetrieverConfig(use_bm25=False, use_rerank=False),
        "bm25": RetrieverConfig(use_dense=False, use_rerank=False),
        "dense+bm25": RetrieverConfig(use_rerank=False),
        "dense+bm25+rerank": RetrieverConfig(),
    }
    for q in ["article 35", "Quel est l'âge minimum d'admission des enfants au travail ?",
              "durée légale du travail 44 heures", "Quelle est la durée du congé de maternité ?"]:
        print("Q:", q)
        for name, cfg in configs.items():
            print(f"   {name:<18}", r.retrieve_articles(q, config=cfg, top_k=5))


def stages() -> None:
    from retrieve import HybridRetriever

    for h in HybridRetriever("index").retrieve("article 35", top_k=3):
        print(h.chunk_id, h.stages)


def generation() -> None:
    from generate import RAGPipeline, make_generator
    from retrieve import HybridRetriever

    gen = make_generator("auto")
    rag = RAGPipeline(HybridRetriever("index"), gen, k_context=5)
    print("générateur :", gen.info())
    for q in ["Quelle est la durée du congé de maternité ?",
              "Combien d'heures de salaire par année d'ancienneté pour l'indemnité de licenciement ?",
              "Quel est le taux normal de la TVA au Maroc ?"]:
        a = rag.answer(q)
        print("=" * 80)
        print("Q :", q)
        print(a.answer)
        print("-> cités", a.cited_articles, "| contexte", a.context_articles, "| refus :", a.refusal_reason)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("demo", choices=["dense", "retrieval", "stages", "generation"])
    {"dense": dense, "retrieval": retrieval, "stages": stages,
     "generation": generation}[ap.parse_args(argv).demo]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
