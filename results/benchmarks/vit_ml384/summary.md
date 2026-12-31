# Benchmark — `vit_ml384`

Généré par `src/benchmark.py report` le 2026-12-10T20:39:34+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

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
| date_utc | 2026-12-10T20:20:44+00:00 |
| paquets | torch 2.5.1, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense+bm25+rerank | 0.825 | 0.963 | 0.963 | 0.902 | 0.886 | 0.955 | 0.955 | oui |

Robustesse (mêmes articles attendus que les 40 questions ; R@5 / MRR, et pour « multi » la part des requêtes dont tous les articles sont dans le top 5) :

| Configuration | fautes R@1 | fautes R@5 | fautes MRR | arabe R@1 | arabe R@5 | arabe MRR | multi R@1 | multi R@5 | multi MRR | multi complet@5 |
|---|---|---|---|---|---|---|---|---|---|---|
| dense+bm25+rerank | 0.762 | 0.963 | 0.863 | 0.675 | 0.938 | 0.785 | 0.444 | 0.847 | 0.958 | 0.667 |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 3 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense+bm25+rerank | 24.7 / 21.0 / 62.8 | 0.4 / 0.4 / 1.1 | 3.3 / 2.8 / 10.0 | 0.1 / 0.1 / 0.3 | 260.0 / 226.9 / 652.1 | **279.4 / 251.9 / 718.9** |
