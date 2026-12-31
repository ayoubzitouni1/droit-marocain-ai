"""
Recherche hybride : dense (BGE-m3 / ChromaDB) + lexical (BM25) -> fusion RRF ->
reranking cross-encoder (bge-reranker-v2-m3).

Chaque composant est activable par paramètre, pour les ablations :

    r = HybridRetriever("index", RetrieverConfig(use_dense=True, use_bm25=False,
                                                  use_rerank=False))
    hits = r.retrieve("Quelle est la durée du préavis ?")

Pipeline
--------
1. dense   : top-`k_dense` chunks par similarité cosinus (requête encodée sans
             préfixe d'instruction, comme le recommande BGE-m3)
2. bm25    : top-`k_bm25` chunks (score > 0), même tokenisation qu'à l'indexation
3. fusion  : Reciprocal Rank Fusion, score(d) = Σ_i w_i / (rrf_k + rang_i(d)),
             rangs à partir de 1, rrf_k = 60 (Cormack et al., 2009). RRF n'utilise
             que les rangs : pas besoin de normaliser des scores BM25 (non bornés)
             et cosinus (≈[0,1]) qui ne sont pas comparables.
             Avec un seul retriever actif, l'ordre est celui de ce retriever.
4. rerank  : les `k_rerank` premiers candidats fusionnés sont rescorés par le
             cross-encoder sur (requête, texte du chunk avec en-tête).
5. dédup   : plusieurs sous-chunks d'un même article -> on garde le mieux classé,
             car l'unité d'évaluation et de citation est l'article.

Le tri est stable et déterministe (égalités départagées par identifiant de chunk).

CLI :
    python src/retrieve.py "article 35" [--no-dense] [--no-bm25] [--no-rerank] [-k 5]
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_utils import tokenize  # noqa: E402

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"   # commit HF épinglé (reproductibilité)
COLLECTION = "code_travail"


@dataclass(frozen=True)
class RetrieverConfig:
    use_dense: bool = True
    use_bm25: bool = True
    use_rerank: bool = True
    k_dense: int = 50
    k_bm25: int = 50
    rrf_k: int = 60
    w_dense: float = 1.0
    w_bm25: float = 1.0
    # taille du pool soumis au cross-encoder. 20 : plus petite valeur sans aucune perte sur les
    # deux jeux (mesuré sur T4 : 10 et 15 perdent des requêtes mots-clés ; 20 = 30 en qualité,
    # reranker 349 -> 234 ms). Choisi sur les jeux d'évaluation : pas de jeu de validation séparé.
    k_rerank: int = 20
    rerank_max_length: int = 512
    rerank_batch_size: int = 16
    top_k: int = 10
    dedup_articles: bool = True
    # --- optimisations (étape 3) ; les valeurs « baseline » reproduisent la version d'origine
    # dense exact (produit scalaire sur les 604 vecteurs lus dans Chroma) ou index HNSW de Chroma.
    # HNSW est approché et son classement variait d'un processus à l'autre (mesuré : 51 requêtes
    # sur 62 dans un ordre différent de l'exact) ; à 604 vecteurs, l'exact est aussi plus rapide.
    dense_backend: str = "exact"          # "exact" | "chroma"
    rerank_sort_by_length: bool = True    # lots de longueurs voisines : moins de remplissage
    rerank_dtype: str = "auto"            # "auto" | "fp16" | "fp32" (voir rerank_dtype_for)
    article_lookup: bool = True           # « article 53 » : l'article cité est placé en tête
    query_device: str = "auto"            # "auto" | "cpu" | "cuda" (voir query_device_for)
    rerank_device: str = "auto"           # "auto" | "cpu" | "cuda" ; RAG_RERANK_DEVICE force le choix
    # --- compréhension de la requête (src/query_understanding.py), sans appel à un LLM
    spell_correct: bool = True            # fautes de frappe corrigées d'après le vocabulaire du corpus
    arabic_dense_only: bool = True        # question en arabe : pas de BM25 (corpus français)
    split_multi: bool = True              # « A ? Et B ? » : une recherche par demande, entrelacées
    legal_synonyms: bool = True           # « enceinte » -> + « grossesse maternité » (BM25 seulement)

    def name(self) -> str:
        parts = [p for p, on in (("dense", self.use_dense), ("bm25", self.use_bm25),
                                 ("rerank", self.use_rerank)) if on]
        return "+".join(parts)


@dataclass
class Hit:
    chunk_id: str
    numero_article: int
    score: float                       # score de l'étape finale
    rank: int
    text: str
    metadata: dict
    stages: dict = field(default_factory=dict)   # rangs/scores par composant (debug, ablations)


# --- Modèles partagés (chargés une seule fois, même entre configurations) --------
def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=4)
def load_embedder(model_name: str, revision: str | None, device: str | None = None):
    import torch
    from sentence_transformers import SentenceTransformer
    dev = device or _device()
    kw = {"torch_dtype": torch.float16} if dev == "cuda" else {}
    return SentenceTransformer(model_name, device=dev, revision=revision, model_kwargs=kw)


SMALL_GPU_GB = 6.0


SMALL_GPU_RERANK_BATCH = 4


def small_gpu() -> bool:
    import torch
    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory / 1e9 < SMALL_GPU_GB


def query_device_for(requested: str = "auto") -> str:
    """Où encoder la REQUÊTE (l'indexation, elle, reste sur GPU). Sur un GPU de moins de 6 Go,
    l'encodeur (1,1 Go) et le reranker en fp32 (2,3 Go) saturent la mémoire : le pilote déborde
    alors en mémoire système et le reranker passe de 3 s à 37 s par requête (mesuré sur GTX
    1650 Ti, 4 Go). On encode donc la requête sur CPU (~0,1 s) sur ces petites cartes.
    RAG_QUERY_DEVICE (cpu | cuda) force le choix."""
    import os
    import torch
    req = os.environ.get("RAG_QUERY_DEVICE", requested)
    if req in ("cpu", "cuda"):
        return req
    if not torch.cuda.is_available():
        return "cpu"
    return "cpu" if torch.cuda.get_device_properties(0).total_memory / 1e9 < SMALL_GPU_GB else "cuda"


def rerank_dtype_for(requested: str = "auto") -> str:
    """Précision du cross-encoder. Règle déterministe (pas de micro-benchmark au démarrage,
    dont le résultat pourrait varier d'un lancement à l'autre) :
    - CPU : fp32 ;
    - GPU avec tensor cores (T4, RTX, A100…) : fp16, nettement plus rapide ;
    - GPU sans fp16 rapide (GTX 16xx — même capacité 7.5 que la T4 mais sans tensor cores —
      et Pascal, capacité < 7.0) : fp32. Mesuré sur GTX 1650 Ti : 30 passages en 3,2 s en
      fp32 contre 14 à 17 s en fp16.
    La variable d'environnement RAG_RERANK_DTYPE (fp16 | fp32) force le choix."""
    import os
    import torch
    req = os.environ.get("RAG_RERANK_DTYPE", requested)
    if req in ("fp16", "fp32"):
        return req
    if not torch.cuda.is_available():
        return "fp32"
    p = torch.cuda.get_device_properties(0)
    if p.major < 7 or "GTX 16" in p.name.upper():
        return "fp32"
    return "fp16"


def rerank_device_for(requested: str = "auto") -> str:
    """Où exécuter le reranker. Par défaut le GPU s'il existe ; RAG_RERANK_DEVICE (cpu | cuda)
    force le choix (comparaison mesurée : docs/CHOIX_TECHNIQUES.md, § mémoire GPU)."""
    import os
    req = os.environ.get("RAG_RERANK_DEVICE", requested)
    return req if req in ("cpu", "cuda") else _device()


@lru_cache(maxsize=4)
def load_reranker(model_name: str, revision: str | None, max_length: int, dtype: str = "fp16",
                  device: str | None = None):
    import torch
    from sentence_transformers import CrossEncoder
    dev = device or _device()
    kw = {"torch_dtype": torch.float16} if dev == "cuda" and dtype == "fp16" else {}
    return CrossEncoder(model_name, device=dev, revision=revision, max_length=max_length,
                        automodel_args=kw)


# « article 53 », « art. 53 », « l'article 53 », « articles 53 et 54 », « article 53 du code du travail »
_ARTICLE_QUERY = re.compile(
    r"^\s*(?:l['’]\s*)?art(?:icle)?s?\.?\s*(\d+(?:\s*(?:,|et|&)\s*\d+)*)\s*"
    r"(?:du\s+code(?:\s+du\s+travail)?)?\s*[?.!]?\s*$", re.IGNORECASE)


def referenced_articles(query: str) -> list[int]:
    """Numéros d'articles si la requête n'est QU'UNE référence (« article 53 », « art. 53 et 54 »),
    sinon []. Une question qui cite un article au passage (« l'article 39 prévoit-il… ») n'est
    pas concernée : sa réponse peut se trouver dans un autre article."""
    m = _ARTICLE_QUERY.match(query)
    return [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []


def rrf_fuse(rankings: list[tuple[list[str], float]], k: int) -> list[tuple[str, float]]:
    """rankings : [(liste d'ids ordonnée, poids)] -> [(id, score RRF)] trié."""
    scores: dict[str, float] = {}
    for ids, w in rankings:
        for r, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + r)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class HybridRetriever:
    def __init__(self, index_dir: str | Path = "index", config: RetrieverConfig | None = None,
                 rerank_model: str = RERANK_MODEL, rerank_revision: str | None = RERANK_REVISION,
                 cache_size: int = 0):
        self.index_dir = Path(index_dir)
        self.config = config or RetrieverConfig()
        self.manifest = json.loads((self.index_dir / "manifest.json").read_text(encoding="utf-8"))
        self.chunks = {}
        with open(self.index_dir / "chunks.jsonl", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                self.chunks[c["id"]] = c
        with open(self.index_dir / "bm25.pkl", "rb") as f:
            b = pickle.load(f)
        self.bm25, self.bm25_ids, self.bm25_stem = b["bm25"], b["ids"], b["stem"]
        # RAG_RERANK_MODEL : chemin d'un reranker fine-tuné (tools/train_retrieval.py), sans révision HF
        import os
        if rerank_model == RERANK_MODEL and os.environ.get("RAG_RERANK_MODEL"):
            rerank_model, rerank_revision = os.environ["RAG_RERANK_MODEL"], None
        self.rerank_model, self.rerank_revision = rerank_model, rerank_revision
        self._collection = None
        self._matrix = None                       # (ids, vecteurs) lus dans Chroma, pour le dense exact
        self.by_article: dict[int, list[str]] = {}
        for cid, c in self.chunks.items():
            self.by_article.setdefault(c["numero_article"], []).append(cid)
        # cache LRU (requête normalisée, configuration) -> résultats ; 0 = désactivé (benchmarks)
        self.cache_size = cache_size
        self._cache: OrderedDict = OrderedDict()
        self._cache_info: dict = {}
        # temps par étape de la dernière requête (s) ; instrumentation pure, lue par
        # benchmark.py et l'app. N'influe sur aucun résultat.
        self.last_timings: dict[str, float] = {}
        # ce que la compréhension de la requête a fait (corrections, langue, découpage) : pour l'app
        self.last_query_info: dict = {}
        self._speller = None

    # -- composants ------------------------------------------------------------
    @property
    def collection(self):
        if self._collection is None:
            import chromadb
            from chromadb.config import Settings
            client = chromadb.PersistentClient(path=str(self.index_dir / "chroma"),
                                               settings=Settings(anonymized_telemetry=False))
            self._collection = client.get_collection(COLLECTION)
        return self._collection

    def embed_query(self, query: str, device: str | None = None) -> np.ndarray:
        d = self.manifest["dense"]
        model = load_embedder(d["model"], d["revision"], query_device_for(device or self.config.query_device))
        return model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]

    @property
    def matrix(self):
        """Vecteurs de tous les chunks, lus une fois dans Chroma (la source persistée)."""
        if self._matrix is None:
            got = self.collection.get(include=["embeddings"])
            ids = list(got["ids"])
            vecs = np.asarray(got["embeddings"], dtype=np.float32)
            order = sorted(range(len(ids)), key=lambda i: ids[i])    # ordre fixe, indépendant du stockage
            self._matrix = ([ids[i] for i in order], vecs[order])
        return self._matrix

    def dense_search(self, query: str, k: int, backend: str = "chroma",
                     device: str | None = None) -> list[tuple[str, float]]:
        t0 = time.perf_counter()
        qv = self.embed_query(query, device).astype(np.float32)
        t1 = time.perf_counter()
        if backend == "exact":
            ids, vecs = self.matrix
            # vecteurs normalisés : produit scalaire = cosinus. Calcul élément par élément plutôt
            # que `vecs @ qv` : ce dernier passe par BLAS multithread, dont les fils d'exécution
            # restent actifs après l'appel et ralentissaient la suite sur CPU (mesuré sur Kaggle,
            # 4 cœurs : encodage de la requête 20 -> 52 ms, BM25 2 -> 7 ms). Ici : ~1 ms, 1 seul fil.
            sims = np.einsum("ij,j->i", vecs, qv, optimize=False)
            top = np.argpartition(-sims, min(k, len(ids) - 1))[: k + 20]
            order = sorted(top.tolist(), key=lambda i: (-float(sims[i]), ids[i]))[:k]
            out = [(ids[i], float(sims[i])) for i in order]
        else:
            r = self.collection.query(query_embeddings=[qv.tolist()], n_results=k, include=["distances"])
            # distance cosinus Chroma = 1 - similarité
            out = [(cid, 1.0 - dist) for cid, dist in zip(r["ids"][0], r["distances"][0])]
        self.last_timings.update(embed_s=t1 - t0, dense_s=time.perf_counter() - t1)
        return out

    def bm25_search(self, query: str, k: int) -> list[tuple[str, float]]:
        toks = tokenize(query, stem=self.bm25_stem, query=True)
        scores = self.bm25.get_scores(toks)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.bm25_ids[i]))
        return [(self.bm25_ids[i], float(scores[i])) for i in order[:k] if scores[i] > 0]

    def rerank(self, query: str, ids: list[str], cfg: RetrieverConfig) -> list[tuple[str, float]]:
        if not ids:
            return []
        dtype = rerank_dtype_for(cfg.rerank_dtype)
        self.last_timings["rerank_dtype"] = dtype
        dev = rerank_device_for(cfg.rerank_device)
        self.last_timings["rerank_device"] = dev
        model = load_reranker(self.rerank_model, self.rerank_revision, cfg.rerank_max_length, dtype, dev)
        order = (sorted(ids, key=lambda i: (len(self.chunks[i]["text"]), i))
                 if cfg.rerank_sort_by_length else list(ids))
        pairs = [(query, self.chunks[i]["text"]) for i in order]
        bs = cfg.rerank_batch_size
        if dev == "cuda" and small_gpu():
            # GPU < 6 Go partagé avec un LLM local : des lots de 16 paires de 512 jetons font
            # déborder la VRAM en mémoire système (reranker 2 s -> 29 s au P95, 41 s au pire).
            # Lots de 4 : P95 2,0 s, et même plus rapide en moyenne (mesuré sur GTX 1650 Ti 4 Go,
            # 17 requêtes : moyenne 7,8 -> 1,6 s ; classements identiques).
            bs = min(bs, SMALL_GPU_RERANK_BATCH)
        self.last_timings["rerank_batch"] = bs
        scores = model.predict(pairs, batch_size=bs,
                               show_progress_bar=False, convert_to_numpy=True)
        return sorted(zip(order, map(float, scores)), key=lambda x: (-x[1], x[0]))

    # -- pipeline --------------------------------------------------------------
    def retrieve(self, query: str, config: RetrieverConfig | None = None, **overrides) -> list[Hit]:
        cfg = replace(config or self.config, **overrides)
        if not (cfg.use_dense or cfg.use_bm25):
            raise ValueError("au moins un retriever (dense ou bm25) doit être actif")

        self.last_timings = {}
        t_start = time.perf_counter()
        key = (" ".join(query.lower().split()), cfg)
        if self.cache_size and key in self._cache:
            self._cache.move_to_end(key)
            self.last_timings.update(cache_hit=1.0, total_s=time.perf_counter() - t_start)
            self.last_query_info = self._cache_info.get(key, {})
            return [replace(h, stages=dict(h.stages), metadata=dict(h.metadata)) for h in self._cache[key]]
        hits = self._retrieve(query, cfg)
        if self.cache_size:
            self._cache_info[key] = self.last_query_info
            self._cache[key] = hits
            if len(self._cache) > self.cache_size:
                old, _ = self._cache.popitem(last=False)
                self._cache_info.pop(old, None)
        self.last_timings["total_s"] = time.perf_counter() - t_start
        return hits

    @property
    def speller(self):
        if self._speller is None:
            from query_understanding import QUESTION_WORDS, SpellCorrector
            self._speller = SpellCorrector((c["text"] for c in self.chunks.values()),
                                           extra_words=QUESTION_WORDS)
        return self._speller

    def _understand(self, query: str, cfg: RetrieverConfig) -> tuple[list[str], RetrieverConfig, dict]:
        """Requête(s) effectivement cherchée(s), configuration ajustée, et trace de ce qui a été fait."""
        from query_understanding import is_arabic, split_questions
        info: dict = {}
        if cfg.arabic_dense_only and cfg.use_dense and is_arabic(query):
            info["langue"] = "ar"
            cfg = replace(cfg, use_bm25=False)
        parts = split_questions(query) if cfg.split_multi else [query]
        if len(parts) > 1:
            info["parties"] = parts
        if cfg.spell_correct and info.get("langue") != "ar":
            fixed = []
            for q in parts:
                q2, fixes = self.speller.correct(q)
                fixed.append(q2)
                if fixes:
                    info.setdefault("corrections", []).extend(fixes)
            parts = fixed
        return parts, cfg, info

    def _retrieve(self, query: str, cfg: RetrieverConfig) -> list[Hit]:
        t0 = time.perf_counter()
        parts, cfg, info = self._understand(query, cfg)
        self.last_query_info = info
        understand_s = time.perf_counter() - t0
        if len(parts) == 1:
            hits = self._retrieve_one(parts[0], cfg)
            self.last_timings["understand_s"] = understand_s
            return hits
        # Questions multiples : la question ENTIÈRE, puis chaque demande, cherchées séparément ;
        # classements entrelacés (1er de l'entière, 1er de A, 1er de B, 2e de l'entière…). La
        # question entière reste en tête parce qu'une relance isolée peut perdre son sujet
        # (« Qui peut diriger un syndicat ? Faut-il être de nationalité marocaine ? » : mesuré,
        # l'article attendu reculait au 2e rang sans elle). Coût : une recherche par demande en
        # plus, uniquement pour ces questions.
        whole = " ".join(parts)
        runs, acc = [], {}
        for q in [whole] + parts:
            self.last_timings = {}
            runs.append(self._retrieve_one(q, cfg))
            for k, v in self.last_timings.items():
                acc[k] = acc.get(k, 0.0) + v if k.endswith("_s") else v
        self.last_timings = {**acc, "understand_s": understand_s}
        hits, seen = [], set()
        for rank in range(max(len(r) for r in runs)):
            for r in runs:
                if rank < len(r) and r[rank].numero_article not in seen:
                    seen.add(r[rank].numero_article)
                    hits.append(replace(r[rank], rank=len(hits) + 1))
        return hits[: cfg.top_k]

    def _retrieve_one(self, query: str, cfg: RetrieverConfig) -> list[Hit]:
        stages: dict[str, dict] = {}
        rankings = []
        if cfg.use_dense:
            dense = self.dense_search(query, cfg.k_dense, cfg.dense_backend, cfg.query_device)
            rankings.append(([c for c, _ in dense], cfg.w_dense))
            for r, (cid, s) in enumerate(dense, 1):
                stages.setdefault(cid, {}).update(dense_rank=r, dense_score=round(s, 4))
        if cfg.use_bm25:
            t0 = time.perf_counter()
            q_lex = query
            if cfg.legal_synonyms:
                from query_understanding import legal_expansion
                extra = legal_expansion(query)
                if extra:
                    q_lex = f"{query} {extra}"
                    self.last_query_info.setdefault("expansion", extra)
            lex = self.bm25_search(q_lex, cfg.k_bm25)
            self.last_timings["bm25_s"] = time.perf_counter() - t0
            rankings.append(([c for c, _ in lex], cfg.w_bm25))
            for r, (cid, s) in enumerate(lex, 1):
                stages.setdefault(cid, {}).update(bm25_rank=r, bm25_score=round(s, 4))

        t0 = time.perf_counter()
        fused = rrf_fuse(rankings, cfg.rrf_k)
        for r, (cid, s) in enumerate(fused, 1):
            stages[cid].update(rrf_rank=r, rrf_score=round(s, 6))
        self.last_timings["fuse_s"] = time.perf_counter() - t0

        refs = [n for n in referenced_articles(query) if n in self.by_article] if cfg.article_lookup else []
        if refs:
            # Voie directe : la requête n'est qu'une référence d'article. L'article cité passe en
            # tête (score 1.0 symbolique), le reste suit l'ordre de la fusion ; pas de reranking,
            # inutile ici (mesuré : le reranker classait déjà ces articles 1ers).
            head = [(cid, 1.0) for n in refs for cid in self.by_article[n]]
            seen_ids = {cid for cid, _ in head}
            final = head + [(cid, s) for cid, s in fused if cid not in seen_ids]
            for cid, _ in head:
                stages.setdefault(cid, {})["article_lookup"] = True
            self.last_timings["article_lookup"] = 1.0
        elif cfg.use_rerank:
            t0 = time.perf_counter()
            final = self.rerank(query, [c for c, _ in fused[: cfg.k_rerank]], cfg)
            self.last_timings["rerank_s"] = time.perf_counter() - t0  # predict() renvoie du numpy : GPU synchronisé
            for r, (cid, s) in enumerate(final, 1):
                stages[cid].update(rerank_rank=r, rerank_score=round(s, 4))
        else:
            final = fused

        hits, seen = [], set()
        for cid, score in final:
            c = self.chunks[cid]
            if cfg.dedup_articles and c["numero_article"] in seen:
                continue
            seen.add(c["numero_article"])
            meta = {k: v for k, v in c.items() if k not in ("text", "body", "header")}
            hits.append(Hit(cid, c["numero_article"], score, len(hits) + 1, c["text"], meta,
                            stages.get(cid, {})))
            if len(hits) >= cfg.top_k:
                break
        return hits

    def retrieve_articles(self, query: str, **kw) -> list[int]:
        return [h.numero_article for h in self.retrieve(query, **kw)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--index", default="index")
    ap.add_argument("-k", "--top-k", type=int, default=5)
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--no-bm25", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    cfg = RetrieverConfig(use_dense=not a.no_dense, use_bm25=not a.no_bm25,
                          use_rerank=not a.no_rerank, top_k=a.top_k)
    hits = HybridRetriever(a.index, cfg).retrieve(a.query)
    if a.json:
        print(json.dumps([asdict(h) for h in hits], ensure_ascii=False, indent=1))
        return 0
    print(f"[{cfg.name()}] {a.query}")
    for h in hits:
        print(f"{h.rank:>2}. art. {h.numero_article:<4} {h.chunk_id:<12} score={h.score:.4f}  {h.stages}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
