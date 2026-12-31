# Benchmark — `qu_gen_ar`

Généré par `src/benchmark.py report` le 2026-12-10T12:37:01+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

## Environnement

| | |
|---|---|

## Pipeline complet (recherche + génération)

### groq:openai/gpt-oss-120b

1 exécution(s), questions par exécution : [11] · nouveaux essais sur quota : 9

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.25 | 0.24 | 0.32 | 0.32 |
| reranker seul | 0.23 | 0.21 | 0.29 | 0.30 |
| génération | 30.95 | 0.90 | 155.22 | 299.35 |
| génération hors attentes de quota | 0.71 | 0.71 | 0.87 | 0.90 |
| **total** | 31.20 | 1.11 | 155.53 | 299.66 |
| 1er fragment affiché, depuis le début de la génération | 30.69 | 0.55 | 154.98 | 299.18 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 0.68 | 0.68 | 0.75 | 0.76 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1187 | 1201 | 1256 |
| sortie (dont réflexion) | 179 | 175 | 251 |
| dont réflexion | 53 | 49 | 102 |

Temps côté serveur Groq : 0.45 s en moyenne (dont file d'attente 0.18 s) ; le reste est le réseau.

Débit apparent : 244 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.939 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.939 |
| Rappel des citations | 1.000 |
| Refus correct, hors périmètre (8) | — |
| Refus à tort, dans le périmètre (40) | 0.000 |
| Recall@5 du contexte fourni | 1.000 |

### local:Qwen/Qwen2.5-7B-Instruct:4bit

1 exécution(s), questions par exécution : [48] · nouveaux essais sur quota : 0

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.30 | 0.29 | 0.35 | 0.63 |
| reranker seul | 0.27 | 0.27 | 0.33 | 0.56 |
| génération | 5.28 | 3.69 | 12.80 | 20.64 |
| génération hors attentes de quota | 5.28 | 3.69 | 12.80 | 20.64 |
| **total** | 5.57 | 3.99 | 13.06 | 21.27 |
| 1er fragment affiché, depuis le début de la génération | 1.47 | 1.39 | 2.00 | 3.53 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 1.77 | 1.67 | 2.31 | 3.76 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1290 | 1277 | 1666 |
| sortie (dont réflexion) | 56 | 32 | 159 |
| dont réflexion | 0 | 0 | 0 |

Débit apparent : 10 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.968 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.968 |
| Rappel des citations | 0.952 |
| Refus correct, hors périmètre (8) | 1.000 |
| Refus à tort, dans le périmètre (40) | 0.225 |
| Recall@5 du contexte fourni | 0.938 |

