# Benchmark — `robust_before`

Généré par `src/benchmark.py report` le 2026-12-10T00:12:49+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

## Environnement

| | |
|---|---|
| gpu | NVIDIA GeForce GTX 1650 Ti |
| gpu_mem_gb | 4.3 |
| gpu_capability | 7.5 |
| cuda | 12.1 |
| python | 3.10.0 |
| cpu_count | 12 |
| disk_free_gb | 141.0 |
| kaggle | None |
| date_utc | 2026-12-10T00:07:03+00:00 |
| paquets | torch 2.5.1+cu121, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | oui |
| bm25 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | oui |
| dense+bm25 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | oui |
| dense+bm25+rerank | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | oui |

Robustesse (mêmes articles attendus que les 40 questions ; R@5 / MRR, et pour « multi » la part des requêtes dont tous les articles sont dans le top 5) :

| Configuration | fautes R@1 | fautes R@5 | fautes MRR | arabe R@1 | arabe R@5 | arabe MRR | multi R@1 | multi R@5 | multi MRR | multi complet@5 |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.675 | 0.912 | 0.798 | 0.600 | 0.875 | 0.729 | 0.278 | 0.694 | 0.792 | 0.417 |
| bm25 | 0.425 | 0.613 | 0.525 | 0.000 | 0.075 | 0.037 | 0.319 | 0.611 | 0.792 | 0.250 |
| dense+bm25 | 0.562 | 0.825 | 0.698 | 0.600 | 0.850 | 0.717 | 0.403 | 0.653 | 0.892 | 0.333 |
| dense+bm25+rerank | 0.775 | 0.963 | 0.863 | 0.675 | 0.938 | 0.785 | 0.444 | 0.764 | 0.958 | 0.500 |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 1 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense | 114.5 / 110.1 / 137.6 | 0.3 / 0.3 / 0.4 | — | 0.1 / 0.1 / 0.1 | — | **115.1 / 110.6 / 138.2** |
| bm25 | — | — | 1.5 / 1.5 / 3.8 | 0.0 / 0.0 / 0.1 | — | **1.6 / 1.6 / 3.9** |
| dense+bm25 | 114.9 / 111.8 / 139.6 | 0.4 / 0.3 / 0.5 | 1.9 / 1.9 / 4.7 | 0.1 / 0.1 / 0.1 | — | **117.4 / 113.0 / 144.1** |
| dense+bm25+rerank | 122.9 / 117.7 / 150.7 | 0.4 / 0.4 / 0.6 | 2.4 / 2.4 / 6.6 | 0.1 / 0.1 / 0.2 | 2593.1 / 2584.1 / 3297.7 | **2719.2 / 2729.0 / 3426.6** |
