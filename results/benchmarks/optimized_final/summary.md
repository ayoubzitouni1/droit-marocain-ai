# Benchmark — `optimized_final`

Généré par `src/benchmark.py report` le 2026-12-10T12:37:01+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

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
| date_utc | 2026-12-09T23:05:57+00:00 |
| paquets | torch 2.5.1, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense | 0.775 | 0.988 | 0.988 | 0.892 | 0.568 | 0.795 | 0.727 | oui |
| bm25 | 0.537 | 0.838 | 0.887 | 0.672 | 0.932 | 0.977 | 1.000 | oui |
| dense+bm25 | 0.650 | 0.912 | 0.938 | 0.786 | 0.750 | 0.795 | 0.834 | oui |
| dense+bm25+rerank | 0.825 | 0.963 | 0.963 | 0.902 | 0.932 | 1.000 | 1.000 | oui |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 3 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense | 21.4 / 20.9 / 24.2 | 0.3 / 0.3 / 0.4 | — | 0.1 / 0.1 / 0.1 | — | **22.0 / 21.5 / 24.7** |
| bm25 | — | — | 2.1 / 2.2 / 3.5 | 0.1 / 0.1 / 0.1 | — | **2.3 / 2.4 / 3.8** |
| dense+bm25 | 21.7 / 21.5 / 24.2 | 0.3 / 0.3 / 0.4 | 2.2 / 2.4 / 3.6 | 0.1 / 0.1 / 0.1 | — | **24.6 / 24.4 / 27.5** |
| dense+bm25+rerank | 23.1 / 22.7 / 25.5 | 0.4 / 0.4 / 0.5 | 2.6 / 2.8 / 4.2 | 0.1 / 0.1 / 0.2 | 195.2 / 194.7 / 245.6 | **202.2 / 218.2 / 273.7** |

## Pipeline complet (recherche + génération)

### groq:openai/gpt-oss-120b

1 exécution(s), questions par exécution : [44] · nouveaux essais sur quota : 47

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.29 | 0.28 | 0.35 | 0.43 |
| reranker seul | 0.26 | 0.26 | 0.32 | 0.40 |
| génération | 8.06 | 8.71 | 11.66 | 21.70 |
| génération hors attentes de quota | 0.67 | 0.65 | 0.95 | 0.99 |
| **total** | 8.35 | 9.01 | 11.98 | 22.01 |
| 1er fragment affiché, depuis le début de la génération | 7.78 | 8.47 | 11.53 | 21.57 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 0.65 | 0.65 | 0.73 | 0.74 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1206 | 1164 | 1533 |
| sortie (dont réflexion) | 153 | 148 | 270 |
| dont réflexion | 34 | 26 | 72 |

Temps côté serveur Groq : 0.44 s en moyenne (dont file d'attente 0.16 s) ; le reste est le réseau.

Débit apparent : 251 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.906 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.974 |
| Rappel des citations | 0.987 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.025 |
| Recall@5 du contexte fourni | 0.963 |

### local:Qwen/Qwen2.5-7B-Instruct:4bit

2 exécution(s), questions par exécution : [48, 48] · nouveaux essais sur quota : 0

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.29 | 0.29 | 0.33 | 0.40 |
| reranker seul | 0.26 | 0.26 | 0.31 | 0.37 |
| génération | 5.43 | 4.55 | 10.69 | 21.73 |
| génération hors attentes de quota | 5.43 | 4.55 | 10.69 | 21.73 |
| **total** | 5.71 | 4.84 | 11.00 | 22.04 |
| 1er fragment affiché, depuis le début de la génération | 1.26 | 1.20 | 1.54 | 3.44 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 1.55 | 1.49 | 1.84 | 3.70 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1327 | 1278 | 1723 |
| sortie (dont réflexion) | 61 | 46 | 133 |
| dont réflexion | 0 | 0 | 0 |

Débit apparent : 10 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.877 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.912 |
| Rappel des citations | 0.908 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.050 |
| Recall@5 du contexte fourni | 0.963 |

