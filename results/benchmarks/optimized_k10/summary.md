# Benchmark — `optimized_k10`

Généré par `src/benchmark.py report` le 2026-12-09T22:31:29+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

## Environnement

| | |
|---|---|
| gpu | Tesla T4 |
| gpu_mem_gb | 15.6 |
| gpu_capability | 7.5 |
| cuda | 12.4 |
| python | 3.10.16 |
| ram_total_gb | 32.9 |
| cpu_count | 4 |
| disk_free_gb | 20.9 |
| kaggle | Batch |
| date_utc | 2026-12-09T21:54:21+00:00 |
| paquets | torch 2.5.1, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense+bm25+rerank | 0.825 | 0.938 | 0.938 | 0.896 | 0.886 | 0.932 | 0.955 | oui |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 2 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense+bm25+rerank | 26.9 / 22.5 / 50.7 | 0.5 / 0.5 / 0.6 | 6.7 / 7.3 / 11.1 | 0.4 / 0.4 / 0.4 | 143.9 / 135.3 / 187.1 | **164.5 / 165.1 / 219.9** |
