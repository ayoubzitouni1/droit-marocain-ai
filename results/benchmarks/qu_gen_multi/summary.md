# Benchmark — `qu_gen_multi`

Généré par `src/benchmark.py report` le 2026-12-10T12:37:03+00:00. Toutes les valeurs sont mesurées ; aucune n'est estimée.

## Environnement

| | |
|---|---|

## Pipeline complet (recherche + génération)

### groq:openai/gpt-oss-120b

1 exécution(s), questions par exécution : [2] · nouveaux essais sur quota : 7

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.76 | 0.76 | 0.77 | 0.77 |
| reranker seul | 0.67 | 0.67 | 0.69 | 0.69 |
| génération | 205.25 | 205.25 | 389.31 | 409.76 |
| génération hors attentes de quota | 0.74 | 0.74 | 0.74 | 0.74 |
| **total** | 206.01 | 206.01 | 390.05 | 410.50 |
| 1er fragment affiché, depuis le début de la génération | 204.97 | 204.97 | 388.98 | 409.43 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 1.28 | 1.28 | 1.28 | 1.28 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1085 | 1085 | 1158 |
| sortie (dont réflexion) | 194 | 194 | 234 |
| dont réflexion | 52 | 52 | 69 |

Temps côté serveur Groq : 0.51 s en moyenne (dont file d'attente 0.11 s) ; le reste est le réseau.

Débit apparent : 204 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 1.000 |
| Précision des citations, élargie (articles complémentaires annotés) | 1.000 |
| Rappel des citations | 1.000 |
| Refus correct, hors périmètre (8) | — |
| Refus à tort, dans le périmètre (40) | 0.000 |
| Recall@5 du contexte fourni | 1.000 |

### local:Qwen/Qwen2.5-7B-Instruct:4bit

1 exécution(s), questions par exécution : [12] · nouveaux essais sur quota : 0

| Latence (s) | moyenne | p50 | p95 | max |
|---|---|---|---|---|
| recherche (dont reranker) | 0.77 | 0.77 | 0.89 | 0.90 |
| reranker seul | 0.68 | 0.68 | 0.80 | 0.81 |
| génération | 7.46 | 7.24 | 10.07 | 12.07 |
| génération hors attentes de quota | 7.46 | 7.24 | 10.07 | 12.07 |
| **total** | 8.22 | 7.97 | 10.83 | 12.85 |
| 1er fragment affiché, depuis le début de la génération | 1.52 | 1.41 | 2.16 | 2.44 |
| **1er fragment affiché, depuis la question** (hors attentes de quota) | 2.29 | 2.20 | 2.91 | 3.14 |

| Jetons par réponse | moyenne | p50 | p95 |
|---|---|---|---|
| entrée (prompt + contexte) | 1299 | 1332 | 1644 |
| sortie (dont réflexion) | 85 | 82 | 125 |
| dont réflexion | 0 | 0 | 0 |

Débit apparent : 11 jetons de sortie/s (latence réseau incluse).

| Qualité (moyenne et min–max sur les exécutions) | valeur |
|---|---|
| Précision des citations | 0.818 |
| Précision des citations, élargie (articles complémentaires annotés) | 0.818 |
| Rappel des citations | 0.833 |
| Refus correct, hors périmètre (8) | — |
| Refus à tort, dans le périmètre (40) | 0.083 |
| Recall@5 du contexte fourni | 0.847 |

