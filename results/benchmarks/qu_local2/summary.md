# Benchmark — `qu_local2`

Généré par `src/benchmark.py report` le 2026-12-10T00:37:19+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

## Environnement

| | |
|---|---|
| gpu | NVIDIA GeForce GTX 1650 Ti |
| gpu_mem_gb | 4.3 |
| gpu_capability | 7.5 |
| cuda | 12.1 |
| python | 3.10.0 |
| cpu_count | 12 |
| disk_free_gb | 141.2 |
| kaggle | None |
| date_utc | 2026-12-10T00:27:45+00:00 |
| paquets | torch 2.5.1+cu121, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense+bm25+rerank | 0.825 | 0.963 | 0.963 | 0.902 | 0.932 | 1.000 | 1.000 | oui |

Robustesse (mêmes articles attendus que les 40 questions ; R@5 / MRR, et pour « multi » la part des requêtes dont tous les articles sont dans le top 5) :

| Configuration | fautes R@1 | fautes R@5 | fautes MRR | arabe R@1 | arabe R@5 | arabe MRR | multi R@1 | multi R@5 | multi MRR | multi complet@5 |
|---|---|---|---|---|---|---|---|---|---|---|
| dense+bm25+rerank | 0.762 | 0.963 | 0.863 | 0.675 | 0.938 | 0.785 | 0.444 | 0.847 | 0.958 | 0.667 |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 1 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense+bm25+rerank | 180.9 / 150.4 / 505.9 | 0.6 / 0.5 / 1.5 | 5.5 / 4.0 / 15.6 | 0.2 / 0.2 / 0.6 | 2977.0 / 2534.1 / 7353.4 | **3048.2 / 2674.0 / 7839.1** |
