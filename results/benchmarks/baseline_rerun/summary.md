# Benchmark — `baseline_rerun`

Généré par `src/benchmark.py report` le 2026-12-10T12:36:59+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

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
| date_utc | 2026-12-09T21:49:35+00:00 |
| paquets | torch 2.5.1, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense | 0.775 | 0.988 | 0.988 | 0.888 | 0.295 | 0.523 | 0.455 | oui |
| bm25 | 0.537 | 0.838 | 0.887 | 0.672 | 0.886 | 0.977 | 0.977 | oui |
| dense+bm25 | 0.650 | 0.912 | 0.938 | 0.786 | 0.477 | 0.705 | 0.643 | oui |
| dense+bm25+rerank | 0.825 | 0.938 | 0.963 | 0.899 | 0.932 | 1.000 | 1.000 | oui |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 3 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense | 20.5 / 20.3 / 22.1 | 4.1 / 4.0 / 4.6 | — | 0.1 / 0.1 / 0.1 | — | **24.8 / 24.5 / 26.7** |
| bm25 | — | — | 2.0 / 2.1 / 3.2 | 0.1 / 0.1 / 0.1 | — | **2.1 / 2.3 / 3.4** |
| dense+bm25 | 20.2 / 20.1 / 21.6 | 4.0 / 3.9 / 4.5 | 2.1 / 2.2 / 3.4 | 0.1 / 0.1 / 0.1 | — | **26.6 / 26.4 / 29.2** |
| dense+bm25+rerank | 21.5 / 21.1 / 23.4 | 4.5 / 4.4 / 5.0 | 2.4 / 2.5 / 3.8 | 0.1 / 0.1 / 0.1 | 385.3 / 387.9 / 465.4 | **414.1 / 416.6 / 495.7** |
