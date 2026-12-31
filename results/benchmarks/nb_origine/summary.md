# Benchmark — `nb_origine`

Généré par `src/benchmark.py report` le 2026-12-12T14:22:03+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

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
| date_utc | 2026-12-12T14:09:51+00:00 |
| paquets | torch 2.5.1, transformers 4.46.3, sentence-transformers 3.3.1, chromadb 0.5.23, rank-bm25 0.2.2, bitsandbytes 0.45.0, accelerate 1.2.1, gradio 5.9.1, numpy 1.26.4 |

## Recherche (sans génération)

Qualité (exécution 1) :

| Configuration | R@1 | R@5 | R@10 | MRR | R@1 mots-clés | R@5 mots-clés | MRR mots-clés | déterministe |
|---|---|---|---|---|---|---|---|---|
| dense | 0.775 | 0.988 | 0.988 | 0.888 | 0.295 | 0.523 | 0.455 | oui |
| bm25 | 0.537 | 0.838 | 0.887 | 0.672 | 0.886 | 0.977 | 0.977 | oui |
| dense+bm25 | 0.650 | 0.912 | 0.938 | 0.786 | 0.477 | 0.659 | 0.620 | oui |
| dense+bm25+rerank | 0.825 | 0.938 | 0.963 | 0.899 | 0.932 | 1.000 | 1.000 | oui |

Robustesse (mêmes articles attendus que les 40 questions ; R@5 / MRR, et pour « multi » la part des requêtes dont tous les articles sont dans le top 5) :

| Configuration | fautes R@1 | fautes R@5 | fautes MRR | arabe R@1 | arabe R@5 | arabe MRR | multi R@1 | multi R@5 | multi MRR | multi complet@5 |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.700 | 0.912 | 0.810 | 0.600 | 0.875 | 0.729 | 0.278 | 0.694 | 0.792 | 0.417 |
| bm25 | 0.425 | 0.613 | 0.525 | 0.000 | 0.075 | 0.037 | 0.319 | 0.611 | 0.792 | 0.250 |
| dense+bm25 | 0.562 | 0.825 | 0.698 | 0.600 | 0.850 | 0.717 | 0.403 | 0.653 | 0.892 | 0.333 |
| dense+bm25+rerank | 0.775 | 0.963 | 0.858 | 0.675 | 0.912 | 0.783 | 0.444 | 0.806 | 0.958 | 0.583 |

Latence par étape, en ms (moyenne / p50 / p95), sur toutes les requêtes × 3 exécutions :

| Configuration | encodage requête | Chroma | BM25 | fusion RRF | reranker | **total** |
|---|---|---|---|---|---|---|
| dense | 19.8 / 19.5 / 21.2 | 3.6 / 3.6 / 4.1 | — | 0.1 / 0.1 / 0.1 | — | **23.6 / 23.3 / 25.1** |
| bm25 | — | — | 1.7 / 1.9 / 3.8 | 0.0 / 0.1 / 0.1 | — | **1.9 / 2.1 / 3.9** |
| dense+bm25 | 19.8 / 19.5 / 21.0 | 3.6 / 3.6 / 4.1 | 1.7 / 1.9 / 3.7 | 0.1 / 0.1 / 0.1 | — | **25.4 / 25.3 / 28.0** |
| dense+bm25+rerank | 20.2 / 20.0 / 21.3 | 4.0 / 4.0 / 4.4 | 2.0 / 2.2 / 4.3 | 0.1 / 0.1 / 0.1 | 415.5 / 417.1 / 500.0 | **442.1 / 443.8 / 524.6** |

## Pipeline complet (recherche + génération)

### groq:openai/gpt-oss-120b

1 exécution(s), questions par exécution : [48] · nouveaux essais sur quota : 50

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.57 | 0.57 | 0.68 | 0.71 |
| reranker seul | 0.53 | 0.54 | 0.65 | 0.68 |
| génération | 7.56 | 7.78 | 11.78 | 12.95 |
| génération hors attentes de quota | 1.08 | 1.13 | 1.24 | 1.26 |
| **total** | 8.13 | 8.39 | 12.37 | 13.62 |
| 1er fragment affiché, depuis le début de la génération | — | — | — | — |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | — | — | — | — |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1203 | 1164 | 1524 |
| sortie (dont réflexion) | 145 | 118 | 251 |
| dont réflexion | 33 | 24 | 80 |

Temps côté serveur Groq : 0.58 s en moyenne (dont file d'attente 0.26 s) ; le reste est le réseau.

Débit apparent : 162 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.925 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.982 |
| Rappel des citations | 0.987 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.050 |
| Recall@5 du contexte fourni | 0.938 |

