# Benchmark — `train_embed`

Généré par `src/benchmark.py report` le 2026-12-13T18:15:35+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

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
| disk_free_gb | 16.3 |
| kaggle | Batch |
| date_utc | 2026-12-13T17:59:31+00:00 |
| paquets | torch 2.5.1, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense | 0.875 | 0.963 | 0.988 | 0.941 | 0.568 | 0.750 | 0.697 | oui |
| dense+bm25+rerank | 0.825 | 0.938 | 0.963 | 0.899 | 0.886 | 0.955 | 0.955 | oui |

Robustesse (mêmes articles attendus que les 40 questions ; R@5 / MRR, et pour « multi » la part des requêtes dont tous les articles sont dans le top 5) :

| Configuration | fautes R@1 | fautes R@5 | fautes MRR | arabe R@1 | arabe R@5 | arabe MRR | multi R@1 | multi R@5 | multi MRR | familier R@1 | familier R@5 | familier MRR | multi complet@5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.850 | 0.963 | 0.918 | 0.787 | 0.938 | 0.858 | 0.319 | 0.972 | 0.833 | 0.643 | 0.917 | 0.776 | 0.917 |
| dense+bm25+rerank | 0.762 | 0.938 | 0.862 | 0.675 | 0.938 | 0.784 | 0.444 | 0.847 | 0.958 | 0.571 | 0.881 | 0.749 | 0.667 |

Barrière G4 (seuil sur le meilleur score du reranker ; l'app utilise 0,01). Dans le périmètre : part **bloquée à tort** ; hors périmètre : part **laissée passer** (le LLM doit alors refuser seul) :

| Configuration | jeu | n | médiane | seuil 0.005 | seuil 0.01 | seuil 0.02 | seuil 0.05 |
|---|---|---|---|---|---|---|---|
| dense+bm25+rerank | questions (bloquée) | 40 | 0.9404 | 0.000 | 0.000 | 0.000 | 0.025 |
| dense+bm25+rerank | hors_perimetre (passe) | 8 | 0.0019 | 0.250 | 0.125 | 0.000 | 0.000 |
| dense+bm25+rerank | fautes (bloquée) | 40 | 0.9026 | 0.000 | 0.000 | 0.025 | 0.025 |
| dense+bm25+rerank | fautes_hors (passe) | 8 | 0.0044 | 0.500 | 0.250 | 0.000 | 0.000 |
| dense+bm25+rerank | multi (bloquée) | 12 | 0.7991 | 0.000 | 0.000 | 0.000 | 0.000 |
| dense+bm25+rerank | familier (bloquée) | 28 | 0.3104 | 0.036 | 0.036 | 0.071 | 0.179 |
| dense+bm25+rerank | familier_hors (passe) | 6 | 0.0017 | 0.167 | 0.167 | 0.000 | 0.000 |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 2 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense | 24.3 / 21.1 / 61.9 | 0.4 / 0.3 / 0.9 | — | 0.1 / 0.1 / 0.2 | — | **26.3 / 22.2 / 63.8** |
| dense+bm25+rerank | 24.3 / 21.0 / 62.2 | 0.4 / 0.4 / 1.1 | 3.0 / 2.6 / 9.5 | 0.1 / 0.1 / 0.3 | 252.9 / 226.1 / 641.8 | **273.5 / 249.3 / 709.6** |
