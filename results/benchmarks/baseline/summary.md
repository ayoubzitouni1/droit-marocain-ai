# Benchmark — `baseline`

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
| date_utc | 2026-12-09T20:03:44+00:00 |
| paquets | torch 2.5.1, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense | 0.775 | 0.988 | 0.988 | 0.888 | 0.295 | 0.523 | 0.455 | oui |
| bm25 | 0.537 | 0.838 | 0.887 | 0.672 | 0.886 | 0.977 | 0.977 | oui |
| dense+bm25 | 0.650 | 0.912 | 0.938 | 0.786 | 0.477 | 0.659 | 0.620 | oui |
| dense+bm25+rerank | 0.825 | 0.938 | 0.963 | 0.899 | 0.932 | 1.000 | 1.000 | oui |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 3 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense | 21.3 / 20.2 / 27.6 | 4.0 / 3.8 / 5.3 | — | 0.1 / 0.1 / 0.1 | — | **25.4 / 24.2 / 33.2** |
| bm25 | — | — | 2.0 / 2.1 / 3.4 | 0.1 / 0.1 / 0.1 | — | **2.2 / 2.3 / 3.5** |
| dense+bm25 | 21.1 / 20.5 / 23.8 | 4.0 / 3.9 / 4.6 | 2.2 / 2.2 / 3.6 | 0.1 / 0.1 / 0.2 | — | **27.6 / 27.2 / 31.4** |
| dense+bm25+rerank | 21.5 / 21.1 / 23.8 | 4.3 / 4.3 / 4.9 | 2.4 / 2.5 / 3.9 | 0.1 / 0.1 / 0.1 | 366.9 / 369.2 / 441.8 | **395.4 / 397.9 / 470.6** |

## Pipeline complet (recherche + génération)

### groq:openai/gpt-oss-120b

2 exécution(s), questions par exécution : [48, 48] · nouveaux essais sur quota : 90

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.46 | 0.47 | 0.55 | 0.57 |
| reranker seul | 0.43 | 0.44 | 0.52 | 0.54 |
| génération | 7.80 | 8.00 | 11.65 | 12.11 |
| génération hors attentes de quota | 0.77 | 0.75 | 1.03 | 1.09 |
| **total** | 8.25 | 8.47 | 12.14 | 12.64 |
| 1er fragment affiché, depuis le début de la génération | — | — | — | — |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | — | — | — | — |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1203 | 1164 | 1539 |
| sortie (dont réflexion) | 146 | 118 | 290 |
| dont réflexion | 33 | 23 | 74 |

Temps côté serveur Groq : 0.53 s en moyenne (dont file d'attente 0.18 s) ; le reste est le réseau.

Débit apparent : 215 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.917 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.987 |
| Rappel des citations | 0.987 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.050 |
| Recall@5 du contexte fourni | 0.938 |

### local:Qwen/Qwen2.5-1.5B-Instruct:4bit

2 exécution(s), questions par exécution : [48, 48] · nouveaux essais sur quota : 0

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.53 | 0.54 | 0.64 | 0.67 |
| reranker seul | 0.50 | 0.51 | 0.61 | 0.64 |
| génération | 7.91 | 6.14 | 23.78 | 27.61 |
| génération hors attentes de quota | 7.91 | 6.14 | 23.78 | 27.61 |
| **total** | 8.44 | 6.65 | 24.39 | 28.09 |
| 1er fragment affiché, depuis le début de la génération | — | — | — | — |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | — | — | — | — |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1323 | 1266 | 1723 |
| sortie (dont réflexion) | 112 | 85 | 345 |
| dont réflexion | 0 | 0 | 0 |

Débit apparent : 14 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.583 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.623 |
| Rappel des citations | 0.797 |
| Refus correct, hors périmètre (8) | 0.625 |
| Refus à tort, dans le périmètre (40) | 0.075 |
| Recall@5 du contexte fourni | 0.938 |

### local:Qwen/Qwen2.5-7B-Instruct:4bit

2 exécution(s), questions par exécution : [48, 48] · nouveaux essais sur quota : 0

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.54 | 0.55 | 0.66 | 0.68 |
| reranker seul | 0.50 | 0.52 | 0.62 | 0.64 |
| génération | 5.51 | 4.52 | 11.25 | 22.38 |
| génération hors attentes de quota | 5.51 | 4.52 | 11.25 | 22.38 |
| **total** | 6.05 | 5.13 | 11.69 | 23.00 |
| 1er fragment affiché, depuis le début de la génération | — | — | — | — |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | — | — | — | — |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1323 | 1266 | 1723 |
| sortie (dont réflexion) | 58 | 42 | 141 |
| dont réflexion | 0 | 0 | 0 |

Débit apparent : 10 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.914 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.937 |
| Rappel des citations | 0.932 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.075 |
| Recall@5 du contexte fourni | 0.938 |

