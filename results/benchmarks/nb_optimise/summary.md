# Benchmark — `nb_optimise`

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
| date_utc | 2026-12-12T14:14:28+00:00 |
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
| dense | 23.5 / 19.7 / 59.6 | 0.3 / 0.3 / 0.9 | — | 0.1 / 0.1 / 0.2 | — | **25.6 / 20.8 / 61.8** |
| bm25 | — | — | 2.0 / 1.9 / 7.8 | 0.1 / 0.1 / 0.2 | — | **3.7 / 2.5 / 9.9** |
| dense+bm25 | 23.2 / 19.7 / 59.2 | 0.3 / 0.3 / 0.9 | 2.8 / 2.3 / 8.5 | 0.1 / 0.1 / 0.3 | — | **27.4 / 23.1 / 69.3** |
| dense+bm25+rerank | 23.8 / 20.1 / 60.1 | 0.4 / 0.4 / 1.0 | 3.1 / 2.5 / 9.5 | 0.1 / 0.1 / 0.3 | 261.6 / 225.5 / 648.5 | **279.7 / 250.4 / 714.8** |

## Pipeline complet (recherche + génération)

### groq:openai/gpt-oss-120b

1 exécution(s), questions par exécution : [48] · nouveaux essais sur quota : 42

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.32 | 0.32 | 0.39 | 0.78 |
| reranker seul | 0.29 | 0.30 | 0.35 | 0.70 |
| génération | 6.99 | 7.65 | 10.89 | 12.79 |
| génération hors attentes de quota | 0.71 | 0.73 | 0.96 | 0.99 |
| **total** | 7.31 | 7.96 | 11.22 | 13.12 |
| 1er fragment affiché, depuis le début de la génération | 6.74 | 7.53 | 10.75 | 12.66 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 0.74 | 0.65 | 1.06 | 1.12 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1208 | 1188 | 1524 |
| sortie (dont réflexion) | 145 | 127 | 263 |
| dont réflexion | 30 | 23 | 68 |

Temps côté serveur Groq : 0.53 s en moyenne (dont file d'attente 0.27 s) ; le reste est le réseau.

Débit apparent : 220 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.902 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.957 |
| Rappel des citations | 0.987 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.025 |
| Recall@5 du contexte fourni | 0.963 |

