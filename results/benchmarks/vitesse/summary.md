# Benchmark — `vitesse`

Généré par `src/benchmark.py report` le 2026-12-10T22:49:29+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

## Environnement

| | |
|---|---|

## Pipeline complet (recherche + génération)

### gemini:gemini-3.8-flash

1 exécution(s), questions par exécution : [17] · nouveaux essais sur quota : 12

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.31 | 0.30 | 0.38 | 0.42 |
| reranker seul | 0.28 | 0.27 | 0.35 | 0.39 |
| génération | 32.59 | 26.42 | 65.32 | 73.31 |
| génération hors attentes de quota | 23.37 | 23.99 | 40.08 | 43.65 |
| **total** | 32.90 | 26.74 | 65.62 | 73.64 |
| 1er fragment affiché, depuis le début de la génération | — | — | — | — |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | — | — | — | — |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1264 | 1203 | 1535 |
| sortie (dont réflexion) | 34 | 15 | 87 |
| dont réflexion | 343 | 381 | 384 |

Débit apparent : 1 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 1.000 |
| Précision des citations, élargie (articles complémentaires annotés) | 1.000 |
| Rappel des citations | 1.000 |
| Refus correct, hors périmètre (8) | — |
| Refus à tort, dans le périmètre (40) | 0.647 |
| Recall@5 du contexte fourni | 1.000 |

### gguf:Qwen/Qwen2.5-1.5B-Instruct-GGUF:q4_k_m

2 exécution(s), questions par exécution : [48, 48] · nouveaux essais sur quota : 0

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.24 | 0.24 | 0.29 | 0.61 |
| reranker seul | 0.22 | 0.21 | 0.27 | 0.53 |
| génération | 0.81 | 0.60 | 2.31 | 4.24 |
| génération hors attentes de quota | 0.81 | 0.60 | 2.31 | 4.24 |
| **total** | 1.05 | 0.85 | 2.54 | 4.49 |
| 1er fragment affiché, depuis le début de la génération | 0.20 | 0.20 | 0.27 | 0.45 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 0.45 | 0.43 | 0.57 | 0.81 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | — | — | — |
| sortie (dont réflexion) | 63 | 43 | 214 |
| dont réflexion | 0 | 0 | 0 |

Débit apparent : 71 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.818 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.818 |
| Rappel des citations | 0.824 |
| Refus correct, hors périmètre (8) | 0.625 |
| Refus à tort, dans le périmètre (40) | 0.075 |
| Recall@5 du contexte fourni | 0.963 |

### gguf:Qwen/Qwen2.5-3B-Instruct-GGUF:q4_k_m

2 exécution(s), questions par exécution : [48, 48] · nouveaux essais sur quota : 0

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.24 | 0.24 | 0.30 | 0.59 |
| reranker seul | 0.22 | 0.21 | 0.27 | 0.52 |
| génération | 1.48 | 1.43 | 2.29 | 3.17 |
| génération hors attentes de quota | 1.48 | 1.43 | 2.29 | 3.17 |
| **total** | 1.72 | 1.68 | 2.63 | 3.41 |
| 1er fragment affiché, depuis le début de la génération | 0.39 | 0.38 | 0.50 | 0.74 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 0.63 | 0.61 | 0.79 | 0.98 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | — | — | — |
| sortie (dont réflexion) | 74 | 70 | 127 |
| dont réflexion | 0 | 0 | 0 |

Débit apparent : 49 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.773 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.803 |
| Rappel des citations | 0.818 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.175 |
| Recall@5 du contexte fourni | 0.963 |

### gguf:Qwen/Qwen2.5-7B-Instruct-GGUF:q4_k_m

2 exécution(s), questions par exécution : [48, 48] · nouveaux essais sur quota : 0

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.23 | 0.23 | 0.29 | 0.59 |
| reranker seul | 0.21 | 0.20 | 0.26 | 0.51 |
| génération | 2.30 | 1.99 | 3.89 | 9.53 |
| génération hors attentes de quota | 2.30 | 1.99 | 3.89 | 9.53 |
| **total** | 2.54 | 2.18 | 4.08 | 9.77 |
| 1er fragment affiché, depuis le début de la génération | 0.73 | 0.71 | 0.95 | 1.23 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 0.96 | 0.94 | 1.25 | 1.48 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | — | — | — |
| sortie (dont réflexion) | 63 | 49 | 127 |
| dont réflexion | 0 | 0 | 0 |

Débit apparent : 25 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.846 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.872 |
| Rappel des citations | 0.872 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.025 |
| Recall@5 du contexte fourni | 0.963 |

### groq:openai/gpt-oss-20b

1 exécution(s), questions par exécution : [48] · nouveaux essais sur quota : 43

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.29 | 0.29 | 0.37 | 0.66 |
| reranker seul | 0.27 | 0.26 | 0.34 | 0.59 |
| génération | 7.77 | 8.50 | 11.24 | 12.44 |
| génération hors attentes de quota | 0.47 | 0.48 | 0.52 | 0.53 |
| **total** | 8.06 | 8.80 | 11.54 | 12.74 |
| 1er fragment affiché, depuis le début de la génération | 7.67 | 8.44 | 11.17 | 12.40 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 0.58 | 0.57 | 0.68 | 0.69 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1208 | 1188 | 1524 |
| sortie (dont réflexion) | 138 | 114 | 261 |
| dont réflexion | 38 | 34 | 82 |

Temps côté serveur Groq : 0.24 s en moyenne (dont file d'attente 0.11 s) ; le reste est le réseau.

Débit apparent : 334 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.838 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.919 |
| Rappel des citations | 0.987 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.025 |
| Recall@5 du contexte fourni | 0.963 |

