# Benchmark — `qu_on`

Généré par `src/benchmark.py report` le 2026-12-10T01:44:37+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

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
| date_utc | 2026-12-10T00:46:10+00:00 |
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
| dense | 0.700 | 0.963 | 0.843 | 0.600 | 0.875 | 0.729 | 0.278 | 0.972 | 0.764 | 0.917 |
| bm25 | 0.562 | 0.838 | 0.695 | 0.000 | 0.075 | 0.037 | 0.319 | 0.556 | 0.774 | 0.250 |
| dense+bm25 | 0.650 | 0.912 | 0.782 | 0.600 | 0.875 | 0.729 | 0.403 | 0.806 | 0.882 | 0.583 |
| dense+bm25+rerank | 0.762 | 0.963 | 0.863 | 0.675 | 0.938 | 0.785 | 0.444 | 0.847 | 0.958 | 0.667 |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 3 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense | 25.7 / 21.6 / 64.0 | 0.4 / 0.3 / 1.0 | — | 0.1 / 0.1 / 0.2 | — | **28.1 / 23.3 / 66.1** |
| bm25 | — | — | 2.2 / 2.1 / 8.5 | 0.1 / 0.1 / 0.2 | — | **4.0 / 2.8 / 10.7** |
| dense+bm25 | 25.4 / 21.5 / 64.9 | 0.4 / 0.3 / 1.0 | 3.3 / 2.7 / 10.0 | 0.1 / 0.1 / 0.4 | — | **30.2 / 25.3 / 76.9** |
| dense+bm25+rerank | 26.3 / 22.2 / 66.9 | 0.5 / 0.4 / 1.2 | 3.7 / 3.0 / 11.3 | 0.1 / 0.1 / 0.4 | 268.8 / 232.3 / 664.6 | **289.8 / 259.1 / 742.8** |
