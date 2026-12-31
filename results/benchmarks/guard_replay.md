# Rejeu des garde-fous après correction du lecteur de citations (2026-12-10)

**Bug :** « (article 496, 2°) » ou « (article 533, 3) » était lu comme deux articles
(496 et 2). L'article 2, absent du contexte, faisait refuser par G3 une réponse sourcée.

**Correctif :** `src/generate.py` (`_CITE_RE`, `_numbers`) : un nombre suivi de « ° », ou
un nombre ≤ 9 placé après un numéro plus grand dans la même citation, est un alinéa.

**Effet mesuré** (`tools/replay_guards.py results`, sur les `raw_answer` déjà enregistrés,
sans rien régénérer) : 16 décisions changent sur 934 réponses, toutes de Qwen2.5-7B,
toutes des refus à tort qui deviennent des réponses citant un article du contexte.
Aucune réponse de gpt-oss-120b (Groq) n'est concernée : ses chiffres sont inchangés.

Les `summary.md` des dossiers de benchmark gardent les valeurs **telles que mesurées**
au moment de l'exécution (avec le bug). Détail ligne par ligne : `guard_replay.txt`.
