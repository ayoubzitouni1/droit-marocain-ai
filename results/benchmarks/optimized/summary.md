# Benchmark — `optimized`

Généré par `src/benchmark.py report` le 2026-12-10T12:37:00+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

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
| date_utc | 2026-12-09T21:52:29+00:00 |
| paquets | torch 2.5.1, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense | 0.775 | 0.988 | 0.988 | 0.892 | 0.568 | 0.795 | 0.727 | oui |
| bm25 | 0.537 | 0.838 | 0.887 | 0.672 | 0.932 | 0.977 | 1.000 | oui |
| dense+bm25 | 0.650 | 0.912 | 0.938 | 0.786 | 0.750 | 0.795 | 0.834 | oui |
| dense+bm25+rerank | 0.825 | 0.938 | 0.963 | 0.899 | 0.932 | 1.000 | 1.000 | oui |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 3 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense | 51.8 / 52.0 / 54.8 | 0.3 / 0.3 / 0.4 | — | 0.2 / 0.2 / 0.2 | — | **52.7 / 52.9 / 55.8** |
| bm25 | — | — | 3.2 / 2.1 / 9.0 | 0.1 / 0.1 / 0.2 | — | **3.4 / 2.3 / 9.6** |
| dense+bm25 | 53.2 / 53.3 / 56.8 | 0.4 / 0.4 / 0.5 | 6.5 / 7.0 / 10.5 | 0.4 / 0.4 / 0.4 | — | **61.0 / 61.2 / 66.8** |
| dense+bm25+rerank | 25.5 / 22.0 / 52.3 | 0.5 / 0.5 / 0.6 | 6.7 / 7.3 / 10.9 | 0.4 / 0.4 / 0.4 | 349.6 / 351.4 / 399.1 | **348.2 / 377.4 / 434.2** |

## Pipeline complet (recherche + génération)

### groq:openai/gpt-oss-120b

1 exécution(s), questions par exécution : [48] · nouveaux essais sur quota : 47

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.42 | 0.42 | 0.48 | 0.51 |
| reranker seul | 0.39 | 0.39 | 0.45 | 0.47 |
| génération | 7.70 | 8.03 | 11.87 | 12.85 |
| génération hors attentes de quota | 0.71 | 0.74 | 0.92 | 0.97 |
| **total** | 8.12 | 8.45 | 12.30 | 13.31 |
| 1er fragment affiché, depuis le début de la génération | 7.48 | 7.65 | 11.63 | 12.70 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 0.80 | 0.79 | 0.96 | 1.00 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1203 | 1164 | 1524 |
| sortie (dont réflexion) | 145 | 118 | 285 |
| dont réflexion | 32 | 23 | 73 |

Temps côté serveur Groq : 0.41 s en moyenne (dont file d'attente 0.17 s) ; le reste est le réseau.

Débit apparent : 253 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.935 |
| Précision des citations, élargie (articles complémentaires annotés) | 1.000 |
| Rappel des citations | 0.984 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.225 |
| Recall@5 du contexte fourni | 0.938 |

### local:Qwen/Qwen2.5-3B-Instruct:4bit

2 exécution(s), questions par exécution : [48, 48] · nouveaux essais sur quota : 0

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.42 | 0.42 | 0.48 | 0.51 |
| reranker seul | 0.39 | 0.39 | 0.45 | 0.47 |
| génération | 7.56 | 6.60 | 14.05 | 26.61 |
| génération hors attentes de quota | 7.56 | 6.60 | 14.05 | 26.61 |
| **total** | 7.98 | 7.02 | 14.46 | 27.02 |
| 1er fragment affiché, depuis le début de la génération | 0.68 | 0.67 | 0.83 | 1.85 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 1.10 | 1.08 | 1.28 | 2.21 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1323 | 1266 | 1723 |
| sortie (dont réflexion) | 83 | 72 | 161 |
| dont réflexion | 0 | 0 | 0 |

Débit apparent : 11 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.801 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.824 |
| Rappel des citations | 0.875 |
| Refus correct, hors périmètre (8) | 0.875 |
| Refus à tort, dans le périmètre (40) | 0.100 |
| Recall@5 du contexte fourni | 0.938 |

### local:Qwen/Qwen2.5-7B-Instruct:4bit

2 exécution(s), questions par exécution : [48, 48] · nouveaux essais sur quota : 0

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.40 | 0.40 | 0.46 | 0.49 |
| reranker seul | 0.37 | 0.37 | 0.42 | 0.45 |
| génération | 5.16 | 4.23 | 10.50 | 21.64 |
| génération hors attentes de quota | 5.16 | 4.23 | 10.50 | 21.64 |
| **total** | 5.56 | 4.66 | 10.85 | 22.04 |
| 1er fragment affiché, depuis le début de la génération | 1.36 | 1.32 | 1.65 | 3.33 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 1.76 | 1.70 | 2.08 | 3.72 |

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

