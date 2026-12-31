# Benchmark — `train_both`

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
| date_utc | 2026-12-13T18:04:17+00:00 |
| paquets | torch 2.5.1, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense | 0.875 | 0.963 | 0.988 | 0.941 | 0.568 | 0.750 | 0.697 | oui |
| dense+bm25+rerank | 0.775 | 0.963 | 0.963 | 0.887 | 0.841 | 0.955 | 0.932 | oui |

Robustesse (mêmes articles attendus que les 40 questions ; R@5 / MRR, et pour « multi » la part des requêtes dont tous les articles sont dans le top 5) :

| Configuration | fautes R@1 | fautes R@5 | fautes MRR | arabe R@1 | arabe R@5 | arabe MRR | multi R@1 | multi R@5 | multi MRR | familier R@1 | familier R@5 | familier MRR | multi complet@5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.850 | 0.963 | 0.918 | 0.787 | 0.938 | 0.858 | 0.319 | 0.972 | 0.833 | 0.643 | 0.917 | 0.776 | 0.917 |
| dense+bm25+rerank | 0.750 | 0.963 | 0.875 | 0.750 | 0.988 | 0.863 | 0.361 | 0.972 | 0.875 | 0.679 | 0.946 | 0.827 | 0.917 |

Barrière G4 (seuil sur le meilleur score du reranker ; l'app utilise 0,01). Dans le périmètre : part **bloquée à tort** ; hors périmètre : part **laissée passer** (le LLM doit alors refuser seul) :

| Configuration | jeu | n | médiane | seuil 0.005 | seuil 0.01 | seuil 0.02 | seuil 0.05 |
|---|---|---|---|---|---|---|---|
| dense+bm25+rerank | questions (bloquée) | 40 | 0.9934 | 0.000 | 0.000 | 0.025 | 0.050 |
| dense+bm25+rerank | hors_perimetre (passe) | 8 | 0.0009 | 0.250 | 0.000 | 0.000 | 0.000 |
| dense+bm25+rerank | fautes (bloquée) | 40 | 0.9719 | 0.000 | 0.025 | 0.075 | 0.100 |
| dense+bm25+rerank | fautes_hors (passe) | 8 | 0.0026 | 0.375 | 0.125 | 0.000 | 0.000 |
| dense+bm25+rerank | multi (bloquée) | 12 | 0.1378 | 0.083 | 0.083 | 0.250 | 0.417 |
| dense+bm25+rerank | familier (bloquée) | 28 | 0.9895 | 0.036 | 0.036 | 0.036 | 0.071 |
| dense+bm25+rerank | familier_hors (passe) | 6 | 0.0037 | 0.500 | 0.167 | 0.167 | 0.167 |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 2 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense | 23.5 / 20.6 / 59.4 | 0.3 / 0.3 / 0.9 | — | 0.1 / 0.1 / 0.2 | — | **25.4 / 21.9 / 61.7** |
| dense+bm25+rerank | 24.1 / 20.9 / 61.5 | 0.5 / 0.4 / 1.2 | 2.9 / 2.4 / 9.4 | 0.1 / 0.1 / 0.3 | 253.6 / 225.9 / 640.9 | **273.9 / 249.5 / 707.4** |
