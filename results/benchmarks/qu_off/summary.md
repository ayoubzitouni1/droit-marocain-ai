# Benchmark — `qu_off`

Généré par `src/benchmark.py report` le 2026-12-10T01:44:36+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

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
| date_utc | 2026-12-10T00:43:06+00:00 |
| paquets | torch 2.5.1, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense | 0.775 | 0.988 | 0.988 | 0.892 | 0.568 | 0.795 | 0.727 | oui |
| bm25 | 0.537 | 0.838 | 0.887 | 0.672 | 0.932 | 0.977 | 1.000 | oui |
| dense+bm25 | 0.650 | 0.912 | 0.938 | 0.786 | 0.750 | 0.795 | 0.834 | oui |
| dense+bm25+rerank | 0.825 | 0.963 | 0.963 | 0.902 | 0.932 | 1.000 | 1.000 | oui |

Robustesse (mêmes articles attendus que les 40 questions ; R@5 / MRR, et pour « multi » la part des requêtes dont tous les articles sont dans le top 5) :

| Configuration | fautes R@1 | fautes R@5 | fautes MRR | arabe R@1 | arabe R@5 | arabe MRR | multi R@1 | multi R@5 | multi MRR | multi complet@5 |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.700 | 0.912 | 0.810 | 0.600 | 0.875 | 0.729 | 0.278 | 0.694 | 0.792 | 0.417 |
| bm25 | 0.425 | 0.613 | 0.525 | 0.000 | 0.075 | 0.037 | 0.319 | 0.611 | 0.792 | 0.250 |
| dense+bm25 | 0.562 | 0.825 | 0.698 | 0.600 | 0.850 | 0.717 | 0.403 | 0.653 | 0.892 | 0.333 |
| dense+bm25+rerank | 0.775 | 0.963 | 0.863 | 0.675 | 0.938 | 0.785 | 0.444 | 0.764 | 0.958 | 0.500 |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 3 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense | 22.6 / 22.1 / 25.6 | 0.4 / 0.4 / 0.4 | — | 0.1 / 0.1 / 0.1 | — | **23.2 / 22.7 / 26.3** |
| bm25 | — | — | 2.0 / 2.1 / 4.5 | 0.1 / 0.1 / 0.1 | — | **2.2 / 2.3 / 4.8** |
| dense+bm25 | 22.2 / 21.8 / 24.2 | 0.4 / 0.3 / 0.4 | 2.1 / 2.2 / 4.5 | 0.1 / 0.1 / 0.2 | — | **24.9 / 24.8 / 28.0** |
| dense+bm25+rerank | 22.7 / 22.3 / 24.7 | 0.4 / 0.4 / 0.5 | 2.3 / 2.6 / 5.0 | 0.1 / 0.1 / 0.2 | 222.7 / 222.9 / 286.0 | **239.8 / 246.8 / 309.6** |
