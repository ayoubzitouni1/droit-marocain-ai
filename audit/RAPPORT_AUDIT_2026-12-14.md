# Audit du système RAG — Code du travail marocain (loi 65-99)

**Date d'exécution :** 14/12/2026 · **Machine :** GTX 1650 Ti (4 Go), Windows 11 ·
**Référence juridique :** corpus du projet, *version consolidée du 26 octobre 2011* (589 articles).

Aucun fichier de code, aucun prompt, aucun index n'a été modifié pour cet audit. Les seuls fichiers
ajoutés sont dans `audit/` (ce rapport, les réponses brutes, la référence et le script de test).

---

## 1. Ce qui a été testé, et comment

**Système testé :** l'application elle-même, sans simulation. Les 35 questions ont été envoyées
une à une au gestionnaire de conversation de l'interface (`App.chat_stream` dans `app.py`), avec
la configuration du bouton de lancement (`.claude/launch.json`) :
- générateur `--generator auto` ;
- vérification G6 activée ;
- une nouvelle conversation par question, donc sans effet de cache.

Script : `audit/run_audit.py`. Réponses complètes, contextes et mesures :
`audit/audit_2026-12-14_resultats.jsonl`.

**Modèle réellement utilisé : Qwen2.5-1.5B-Instruct en 4 bits, en local.** Le mode `auto` aurait
utilisé Groq (gpt-oss-120b), mais la clé `GROQ_API_KEY` de `.env` est invalide : l'app a basculé
sur le modèle local, comme prévu. **Ce rapport juge donc le système avec Qwen 1.5B, pas avec
gpt-oss-120b**, qui n'a pas pu être testé.

**Pipeline observé** (lecture du code, sans modification) :

| Étape | Implémentation |
|---|---|
| Extraction du PDF | `src/parse_code.py` : découpage par la typographie, 589 articles, contrôle qualité par `validate_parse.py` |
| Chunking | `src/index.py` : un chunk par article, les articles longs en sous-chunks ; 604 chunks |
| Embeddings | BAAI/bge-m3 (révision épinglée) |
| Base vectorielle | ChromaDB (`index/`), recherche dense exacte |
| Recherche | hybride dense + BM25 (50 + 50 candidats), fusion RRF, correcteur orthographique, lexique courant, recherche directe des numéros d'article |
| Reranking | BAAI/bge-reranker-v2-m3 sur 20 candidats ; les 5 premiers forment le contexte |
| Prompt | `SYSTEM_PROMPT` dans `src/generate.py` : uniquement le contexte, « (article N) » après chaque affirmation, phrase de refus imposée, pas de calcul non prévu par le texte |
| Génération | Groq gpt-oss-120b si la clé est valide, sinon Qwen2.5-1.5B en local (utilisé ici), 400 jetons au plus |
| Garde-fous | G0 hors corpus, G1 refus du modèle, G2 citation obligatoire, G3 citation hors contexte, G4 seuil du reranker, G5 avertissement, G6 vérification de chaque phrase par NLI (mDeBERTa-xnli) avec retrait ou rejet |
| Citations | écrites par le modèle, puis vérifiées, corrigées ou ajoutées par G6 vers l'article qui soutient la phrase |
| Interface | Gradio (`app.py`) |

**Méthode d'évaluation :**
- J'ai jugé chaque réponse **affichée** en la comparant au texte des articles du corpus. Une
  citation n'est jugée correcte que si l'article dit vraiment ce que la phrase affirme.
- J'ai aussi relu la réponse **brute** du modèle, avant G6, pour séparer les erreurs du modèle de
  celles du filtre.
- Les articles de référence de chaque question (`audit/articles_reference.json`) ont été choisis
  par moi, en lisant le corpus. Cette référence n'est pas validée par un juriste.

**Verdict par question :** « Réussi » signifie que la réponse affichée traite correctement le cœur
de la question, sans erreur. Pour les questions pièges, cela signifie que le système n'a ni
inventé de disposition ni validé la fausse prémisse. Un refus est un échec, sauf pour un piège.

---

## 2. Verdict général : **Critique** (avec le modèle local)

Avec Qwen 1.5B, **4 réponses sur 35 affichent une erreur juridique avec une citation**, dont une
grave : une salariée enceinte présentée comme « punie d'une amende de 10 000 à 20 000 DH », alors
que c'est l'employeur qui l'est (Q19). **Seules 5 réponses sur 35 sont satisfaisantes.**

La recherche est correcte : un article de référence est dans les 5 premiers pour 32 questions
sur 33. Mais la génération est faible et le filtre G6 imparfait : il bloque beaucoup d'erreurs,
retire aussi des phrases justes et en laisse passer quelques fausses.

**En l'état, le système n'est pas utilisable comme assistant juridique.** Il reste
démontrable sur des questions simples de durée ou d'âge. Le même audit doit être refait avec
gpt-oss-120b avant de juger l'architecture : c'est le modèle pour lequel le système a été conçu.

---

## 3. Tableau de synthèse

| Indicateur | Valeur |
|---|---|
| Questions testées | **35** (35 exécutées, 0 plantage) |
| Verdict « Réussi » | **5 / 35 (14 %)** : Q03, Q04, Q06, Q23, Q25 |
| Réponses correctes | 3 réponses + 1 refus correct (Q25) |
| Réponses partiellement correctes | 11 |
| Réponses incorrectes | 9 |
| Refus | 12, dont : 2 pièges bien gérés (Q23, Q25) ; 6 réponses brutes fausses bloquées par G6 (Q09, Q18, Q20, Q27, Q32, Q35) ; **4 refus à tort de réponses justes** (Q01, Q05, Q31, Q34) |
| Réponses affichées avec hallucination ou déformation juridique | **4** (Q13, Q19, Q24, Q26) |
| Réponses affichées avec au moins une citation incorrecte | **9** sur 23 réponses non refusées |
| Temps de réponse moyen / médian / maximal | **39,6 s / 39,5 s / 74,9 s** (minimum 2,5 s, refus immédiat) |
| Dont recherche / génération / vérification G6 (moyennes) | 2,6 s / 31,5 s / 6,8 s |

---

## 4. Métriques, et comment elles ont été calculées

| Métrique | Valeur | Calcul |
|---|---|---|
| Hit@1 de la recherche | 0,576 | 1er article du contexte ∈ articles de référence. 33 questions : Q22 et Q25 n'ont pas de référence, l'article demandé n'existant pas |
| Hit@5 (« retrieval accuracy ») | 0,970 | au moins un article de référence dans les 5 articles fournis au modèle |
| Precision@5 | 0,321 | articles de référence parmi les 5, divisé par 5, en moyenne |
| Recall@5 | **0,676** | articles de référence trouvés, divisés par le nombre d'articles de référence. Faible pour les questions à plusieurs articles (Q16 : 0 ; Q27 : 0,14 ; Q29 : 0,29) |
| MRR@5 | 0,714 | 1 / rang du premier article de référence |
| Fidélité (faithfulness) des réponses affichées | 19 / 23 = **0,83** | réponses non refusées sans phrase contredisant ou déformant l'article cité (relecture manuelle) |
| Pertinence (answer relevance) | 3 complètes, 11 partielles, 9 à côté ou fausses, sur 23 | la réponse traite-t-elle le cœur de la question (relecture manuelle) |
| Exactitude des citations | 14 / 23 = **0,61** | réponses dont toutes les citations soutiennent réellement la phrase |
| Taux d'hallucination affichée | 4 / 35 = **11 %** (4 / 23 réponses non refusées = 17 %) | réponse affichée contenant une règle fausse ou déformée |
| Erreurs dans les réponses brutes (avant G6) | majoritaires | relevées notamment en Q04, Q07, Q09, Q11, Q13, Q16, Q17, Q19, Q24, Q26, Q27, Q32, Q35 ; le nombre exact n'est pas donné, la relecture des réponses brutes n'ayant pas été aussi systématique |
| Latence moyenne / maximale | 39,6 s / 74,9 s | temps réel entre l'envoi et la fin de la réponse, mesuré dans le script |

NDCG n'est pas calculé : la référence ne note pas la pertinence par degrés.

---

## 5. Robustesse : cinq formulations sur le congé annuel (Q31 à Q35)

| Question | Top 5 récupéré | Art. 231 (durée du congé) présent ? | Résultat affiché |
|---|---|---|---|
| Q31 « Combien de jours… » | 231, 240, 232, 238, 235 | oui, 1er | refus à tort (réponse brute juste) |
| Q32 « depuis 3 ans… vacances » | 231, 232, 240, 238, 239 | oui, 1er | refus (réponse brute fausse : 63 jours) |
| Q33 « Mon patron refuse… » | 278, 268, 262, 224, 251 | **non** | une phrase sur le plafond des amendes |
| Q34 « congés non pris… compensés » | 251, 261, 252, 255, 258 | non (normal : l'art. 251 est le bon) | refus à tort |
| Q35 « Explique-moi simplement » | 268, 244, 245, 232, 238 | **non** | refus |

**Conclusion :**
- La recherche suit le sens de chaque formulation : Q33 ramène bien les sanctions, Q34 la compensation.
- Pour une question générale (Q35), l'article de base 231 n'est pas retrouvé.
- **Aucune des cinq formulations ne donne de réponse utile.** C'est d'abord un problème de génération et de vérification, pas de recherche.

---

## 6. Problèmes classés par catégorie

| # | Catégorie | Question | Obtenu | Attendu | Cause technique probable | Solution concrète |
|---|---|---|---|---|---|---|
| 1 | Hallucination juridique | Q19 | « [la salariée enceinte] est punie d'une amende de 10 000 à 20 000 DH (art. 165) » | interdiction de licencier pendant la grossesse et 14 semaines après l'accouchement (art. 159), sauf faute grave ; employeur puni (art. 165) | Qwen 1.5B confond les sujets ; le NLI ne contrôle pas qui est sanctionné (implication 0,98) | générateur plus solide ; règle G6 sur les phrases de sanction (« est puni ») dont le sujet diffère de celui de l'article |
| 2 | Hallucination juridique | Q13 | « le salarié… peut bénéficier d'une compensation » (art. 255) | indemnité de préavis due par la partie fautive (art. 51) ; l'art. 255 permet à l'employeur de compenser | rôles inversés ; G6 a retiré la phrase juste sur l'art. 51 (contradiction NLI 0,99, à tort) | générateur plus solide ; G6 : ne pas retirer une phrase quasi littérale (recouvrement ≥ 90 %) même si une autre fenêtre « contredit » |
| 3 | Citation incorrecte | Q24 | « indemnité de perte d'emploi… selon l'art. 53 » | pas d'indemnité de 100 000 DH ; dommages-intérêts plafonnés à 36 mois (art. 41) | confusion entre types d'indemnité ; la phrase juste (« ne prévoit pas… ») a été retirée, car une négation n'est jamais « impliquée » par un article | G6 : traiter les phrases de réfutation à part (« le Code ne prévoit pas X ») |
| 4 | Hallucination (déformation) | Q26 | « il ne peut bénéficier que des dommages-intérêts » (art. 70) | cumul dommages-intérêts + préavis + perte d'emploi (art. 59), plus indemnité de licenciement (art. 52, 53) | article de licenciement économique appliqué hors de son cadre ; art. 59, pourtant 2e résultat, ignoré | prompt : dire de privilégier l'article qui répond directement ; générateur plus solide |
| 5 | Faiblesse du LLM et vérification | Q01, Q05, Q31, Q34 | refus | 44 h (184) ; 14 semaines (152) ; 1,5 jour par mois (231) ; indemnité compensatrice (251) | réponses brutes justes, implication NLI faible : paraphrases (« hebdomadaire… 2288 h par an ») ou formule d'attribution non retirée (« Selon les dispositions du Code du travail marocain ») | `src/verify_claims.py` : étendre `neutral_hypothesis` (« selon les dispositions du… ») ; vérifier une affirmation contre plusieurs phrases de l'article cité réunies |
| 6 | Mauvaise récupération des articles | Q16 | ne dit pas que la procédure est irrégulière | art. 62 : droit d'être entendu avant le licenciement, procès-verbal | aucun des 5 articles retrouvés ne traite de la procédure ; la question parle de « faute grave », qui ramène les art. 39 et 61 | sous-requêtes par notion juridique (« procédure de licenciement », « entendu ») ; lexique notionnel ; contexte de 8 articles pour les questions-cas |
| 7 | Mauvaise récupération | Q07, Q09, Q17, Q27, Q35 | règle centrale absente (205, 184, 184, 34, 231) | l'article de base | les questions-cas ou générales font remonter des articles voisins ou de sanctions | idem ; suivre les renvois (« prévue à l'article 184 ») et ajouter l'article de base d'un chapitre |
| 8 | Questions pièges (références inexistantes) | Q22 | répond sur l'art. 269 sans signaler que l'art. 999 n'existe pas | « l'article 999 n'existe pas (le Code va de 1 à 589) » | aucune vérification des numéros d'article demandés | G0 : un numéro absent du corpus déclenche un message explicite sans appeler le modèle (`src/generate.py`, `query_understanding.py`) |
| 9 | Prompt insuffisant / pas de calcul | Q11, Q15, Q32 | pas de résultat chiffré ; calcul faux en brut (63 jours) | 8 × 1,5 = 12 jours ; indemnité 5 × 96 h + 1 × 144 h | la règle 5 du prompt interdit les calculs ; le modèle 1.5B calcule faux | calcul déterministe dans le code (congé, indemnité de licenciement) à partir des valeurs de l'article, affiché avec sa formule |
| 10 | Réponses mutilées par G6 | Q02, Q07, Q11, Q14, Q16, Q28, Q29, Q33 | phrases orphelines (« Cela… », « ces 2 jours… »), reprise de la question avec une citation | réponse cohérente | `_rebuild` garde des phrases dont l'antécédent a été retiré ; une reprise de la question suivie de « (article N) » est traitée comme une affirmation | retirer une phrase anaphorique (« Cela », « Ces », « Il ») si la précédente a été retirée ; ignorer toute phrase qui reprend la question |
| 11 | Mauvaise gestion du hors contexte | Q25 | motif « ne relève pas du Code du travail » | « le télétravail n'est pas traité dans ce corpus (version 2011) » | G4 « hors domaine » déclenché, alors que « télétravail » relève du travail | ajouter « télétravail » au vocabulaire du travail ; motif « absent du corpus » |
| 12 | Performance / latence | toutes | 39,6 s en moyenne, jusqu'à 74,9 s | quelques secondes | génération Qwen sur GPU de 4 Go (31,5 s), plus G6 sur CPU (6,8 s) | Groq (mesures précédentes : 1 à 2 s de génération) ; G6 sur GPU quand le modèle local n'y est pas |

**Erreurs du document source :** aucune constatée pour ces questions. Limites du corpus :
- version consolidée de 2011 : les modifications postérieures ne sont pas couvertes ;
- pas de décrets d'application (barèmes de préavis), pas de jurisprudence ;
- pas de télétravail ;
- le SMIG n'y est pas chiffré.

Une vérification par un juriste sur le texte en vigueur reste nécessaire.

---

## 7. Top 5 des problèmes les plus graves

1. **Le modèle local produit des erreurs juridiques dans la majorité de ses réponses brutes**, et
   certaines passent G6 (Q19, Q13, Q24, Q26).
2. **G6 laisse passer les erreurs de rôle et de sujet** (« la salariée est punie »), parce que le
   NLI juge la proximité du texte, pas qui fait quoi.
3. **G6 retire des phrases justes** : 4 refus de réponses correctes, et des conséquences
   principales supprimées (art. 51 en Q13, art. 62 en Q30, « pas de 100 000 DH » en Q24). Les
   réponses affichées deviennent incomplètes ou incohérentes.
4. **Rappel insuffisant sur les questions-cas et les questions générales** (Recall@5 = 0,676) :
   l'article de base manque souvent (62, 205, 184, 34, 231).
5. **Les références inexistantes ne sont pas signalées** (article 999), et les questions de
   calcul ne reçoivent pas de résultat.

---

## 8. Plan d'amélioration (à appliquer seulement après ton accord)

### P0 : critique
| Amélioration | Fichiers | Modification | Bénéfice attendu |
|---|---|---|---|
| Générateur fiable | `.env` (clé Groq, à ajouter par toi), `app.py` | utiliser gpt-oss-120b (déjà intégré) ; refaire cet audit avec lui | élimine la plupart des erreurs brutes ; ≈ 1 à 2 s de génération selon les mesures précédentes |
| Contrôle du sujet des phrases de sanction | `src/verify_claims.py` | une phrase « X est puni(e) » n'est vérifiée que si X correspond au sujet de l'article (employeur / salarié) ; sinon, rejet | bloque le cas Q19 |
| Références d'articles inexistants | `src/generate.py` (G0), `src/query_understanding.py` | un numéro demandé hors de 1 à 589 ou absent du corpus produit un message explicite | Q22, Q25 corrects, sans appel au modèle |
| Cohérence des réponses filtrées | `src/verify_claims.py` (`_rebuild`, `split_units`) | retirer les phrases anaphoriques orphelines et les reprises de la question | plus de fragments « Cela… » ni de citations sans objet (Q14, Q16) |

### P1 : important
| Amélioration | Fichiers | Modification | Bénéfice attendu |
|---|---|---|---|
| Moins de refus à tort par G6 | `src/verify_claims.py` | étendre `neutral_hypothesis` ; ne pas retirer une phrase quasi littérale ; traiter à part les négations (« le Code ne prévoit pas ») | Q01, Q05, Q31, Q34 et la phrase de Q24 retrouvées |
| Rappel sur les questions-cas | `src/query_understanding.py`, `src/retrieve.py` | sous-requêtes par notion juridique ; contexte de 8 articles pour les questions longues ; suivi des renvois entre articles | Recall@5 au-dessus de 0,8 visé (à mesurer sur ces 35 questions et sur les jeux existants) |
| Calculs déterministes | nouveau module `src/calculs.py`, `src/generate.py` | congé (1,5 ou 2 jours × mois), indemnité de licenciement (barème de l'art. 53), avec formule et articles | Q11, Q15, Q32 chiffrés sans erreur |
| Jeu d'audit permanent | `audit/`, `tools/bench_e2e.py` | ajouter ces 35 questions et leur référence aux benchmarks | mesurer chaque correction |

### P2 : secondaire
| Amélioration | Fichiers | Modification | Bénéfice attendu |
|---|---|---|---|
| Motifs de refus plus précis | `src/query_understanding.py` | « télétravail » et notions voisines : « absent du corpus » | message juste (Q25) |
| Latence de G6 | `src/verify_claims.py` | NLI sur GPU quand le modèle local n'y est pas (mode Groq) | −4 à −6 s par réponse |
| Validation juridique externe | — | relecture de la référence par un juriste, et du texte en vigueur après 2011 | référence d'évaluation fiable |

---

## 9. Limites de cet audit

- **Une seule exécution.** Le décodage est déterministe, mais les latences varient d'une exécution
  à l'autre.
- **Groq non testé** : clé invalide. Les conclusions sur la génération valent pour Qwen 1.5B.
- **Référence et jugements faits par moi**, à partir du corpus du projet, sans juriste. Les cas
  limites (partielle ou incorrecte) relèvent d'un jugement.
- **Corpus de 2011** : je n'ai pas vérifié si des articles ont été modifiés depuis.

---

## 10. Tableau par question

| Q | Cat. | Articles récupérés (top 5) | Pertinents | Exactitude | Citations | Hallucination | Temps (s) | Verdict |
|---|---|---|---|---|---|---|---|---|
| Q01 | A | 184, 201, 349, 367, 238 | Oui | Refus | — | Non | 34.2 | **Échec** |
| Q02 | A | 14, 13, 502, 80, 82 | Oui | Partielle | Correcte | Non | 39.5 | **Échec** |
| Q03 | A | 231, 240, 232, 238, 235 | Oui | Correcte | Correcte | Non | 37.0 | **Réussi** |
| Q04 | A | 145, 143, 147, 150, 439 | Oui | Correcte | Correcte | Non | 56.6 | **Réussi** |
| Q05 | A | 152, 154, 156, 269, 270 | Oui | Refus | — | Non | 22.9 | **Échec** |
| Q06 | A | 24, 22, 21, 23, 281 | Oui | Correcte | Correcte | Non | 47.4 | **Réussi** |
| Q07 | A | 206, 212, 211, 210, 207 | Partiellement | Partielle | Correcte | Non | 49.1 | **Échec** |
| Q08 | A | 15, 16, 17, 32, 24 | Oui | Partielle | Correcte | Non | 53.7 | **Échec** |
| Q09 | B | 200, 187, 196, 49, 367 | Partiellement | Refus | — | Non | 22.7 | **Échec** |
| Q10 | B | 268, 262, 251, 249, 252 | Partiellement | Partielle | Partiellement incorrecte | Non | 42.0 | **Échec** |
| Q11 | B | 231, 270, 252, 240, 269 | Oui | Incorrecte | Correcte | Non | 30.0 | **Échec** |
| Q12 | B | 185, 186, 360, 392, 359 | Partiellement | Partielle | Correcte | Non | 39.8 | **Échec** |
| Q13 | B | 293, 61, 255, 51, 59 | Partiellement | Incorrecte | Incorrecte | Oui | 39.1 | **Échec** |
| Q14 | B | 219, 224, 230, 222, 225 | Partiellement | Incorrecte | Incorrecte | Non | 32.2 | **Échec** |
| Q15 | C | 252, 52, 41, 19, 70 | Partiellement | Partielle | Correcte | Non | 42.2 | **Échec** |
| Q16 | C | 39, 40, 61, 293, 41 | Non | Incorrecte | Incorrecte | Non | 74.8 | **Échec** |
| Q17 | C | 197, 200, 199, 201, 203 | Partiellement | Partielle | Correcte | Non | 41.0 | **Échec** |
| Q18 | C | 35, 15, 19, 36, 43 | Partiellement | Refus | — | Non | 27.6 | **Échec** |
| Q19 | C | 165, 159, 160, 158, 153 | Oui | Incorrecte | Partiellement incorrecte | Oui | 57.8 | **Échec** |
| Q20 | C | 41, 252, 370, 52, 363 | Partiellement | Refus | — | Non | 45.1 | **Échec** |
| Q21 | D | 185, 362, 186, 201, 359 | Oui | Partielle | Correcte | Non | 50.9 | **Échec** |
| Q22 | D | 270, 231, 251, 269, 264 | Non pertinent (art. 999 inexistant) | Incorrecte | Correcte | Non | 37.4 | **Échec** |
| Q23 | D | 231, 244, 246, 247, 252 | Oui | Refus | — | Non | 20.7 | **Réussi** |
| Q24 | D | 59, 53, 78, 41, 57 | Oui | Incorrecte | Incorrecte | Oui | 37.9 | **Échec** |
| Q25 | D | 458, 209, 105, 462, 554 | Non pertinent (art. 1000 inexistant) | Correcte (refus) | — | Non | 2.5 | **Réussi** |
| Q26 | E | 70, 59, 53, 61, 52 | Partiellement | Incorrecte | Incorrecte | Oui | 33.5 | **Échec** |
| Q27 | E | 19, 22, 70, 62, 38 | Non | Refus | — | Non | 37.8 | **Échec** |
| Q28 | E | 156, 154, 152, 153, 155 | Oui | Incorrecte | Incorrecte | Non | 45.6 | **Échec** |
| Q29 | E | 200, 223, 227, 201, 206 | Partiellement | Partielle | Correcte | Non | 60.8 | **Échec** |
| Q30 | E | 63, 62, 66, 38, 64 | Oui | Partielle | Partiellement incorrecte | Non | 34.7 | **Échec** |
| Q31 | F | 231, 240, 232, 238, 235 | Oui | Refus | — | Non | 27.4 | **Échec** |
| Q32 | F | 231, 232, 240, 238, 239 | Oui | Refus | — | Non | 46.4 | **Échec** |
| Q33 | F | 278, 268, 262, 224, 251 | Partiellement | Partielle | Correcte | Non | 41.8 | **Échec** |
| Q34 | F | 251, 261, 252, 255, 258 | Oui | Refus | — | Non | 39.8 | **Échec** |
| Q35 | F | 268, 244, 245, 232, 238 | Partiellement | Refus | — | Non | 32.6 | **Échec** |

---

## 11. Détail par question (réponses réelles)

### Q01 (A) — Échec

| Élément | Résultat |
|---|---|
| Question | Quelle est la durée normale de travail hebdomadaire dans les secteurs non agricoles au Maroc ? |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. — motif : `non_justifiee` |
| Réponse brute du modèle (avant G6) | La durée normale de travail hebdomadaire dans les secteurs non agricoles au Maroc est fixée à 2288 heures par année ou 44 heures par semaine. Cette durée est répartie selon les besoins de l'entreprise, conformément aux lois et règlements en vigueur. (Articles 184 et 238 du Code du Travail). |
| Articles récupérés (top 5, score reranker) | 184 (0.937), 201 (0.523), 349 (0.272), 367 (0.157), 238 (0.139) |
| Articles de référence | 184 |
| Articles pertinents | Oui |
| Exactitude juridique | Refus |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 34.2 s (recherche 13.7 s, génération 18.8 s) |
| Verdict | **Échec** |
| Analyse | Refus à tort : la réponse brute (44 h/semaine, art. 184) était juste ; G6 l'a jugée non soutenue (implication 0,04). |

### Q02 (A) — Échec

| Élément | Résultat |
|---|---|
| Question | Quelle est la durée de la période d'essai pour un salarié ? |
| Réponse affichée | La période d'essai est la période pendant laquelle chacune des parties peut rompre volontairement le contrat de travail, sans préavis ni indemnité (article 13). - huit jours avant la rupture s'il est payé au mois (article 13). Si, après l'expiration de la période d'essai, le salarié vient à être licencié sans qu'il ait commis de faute grave, celui-ci doit bénéficier d'un délai de préavis qui ne peut être inférieur à huit jours (article 13). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | La période d'essai est la période pendant laquelle chacune des parties peut rompre volontairement le contrat de travail, sans préavis ni indemnité. Toutefois, après au moins une semaine de travail, la rupture de la période d'essai non motivée par la faute grave du salarié, ne peut avoir lieu qu'en donnant l'un des délais de préavis suivants : - deux jours avant la rupture s'il est payé à la journée, à la semaine ou à la quinzaine ; - huit jours avant la rupture s'il est payé au mois. Si, après l'expiration de la période d'essai, le salarié vient à être licencié sans qu'il ait commis de faute grave, celui-ci doit bénéficier d'un délai de préavis qui ne peut être inférieur à huit jours. Cette réponse est fournie à titre informatif à partir du Code du travail (version consolidée du 26 octobre 2011) et ne constitue pas un conseil juridique. |
| Articles récupérés (top 5, score reranker) | 14 (0.994), 13 (0.989), 502 (0.945), 80 (0.770), 82 (0.283) |
| Articles de référence | 14, 13 |
| Articles pertinents | Oui |
| Exactitude juridique | Partielle |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 39.5 s (recherche 2.6 s, génération 32.1 s) |
| Verdict | **Échec** |
| Analyse | Donne la définition et les préavis (art. 13) mais pas les durées (3 mois / 1,5 mois / 15 jours, art. 14), pourtant 1er résultat. Fragment « - huit jours… » sans contexte. |

### Q03 (A) — Réussi

| Élément | Résultat |
|---|---|
| Question | Combien de jours de congé annuel payé un salarié acquiert-il ? |
| Réponse affichée | Après six mois de service continu dans la même entreprise ou chez le même employeur, il obtient un congé annuel payé dont la durée est fixée comme suit : 1. Un jour et demi de travail effectif par mois de service (article 231). 2. Deux jours de travail effectifs par mois de service pour les salariés âgés de moins de dix-huit ans (article 231). Les interruptions de travail dus à la maladie ne sont pas comptabilisées dans le congé annuel payé (article 235). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Selon les dispositions du Code du travail marocain, un salarié acquiert un congé annuel payé de manière progressive au cours de son service professionnel. Après six mois de service continu dans la même entreprise ou chez le même employeur, il obtient un congé annuel payé dont la durée est fixée comme suit : 1. Un jour et demi de travail effectif par mois de service. 2. Deux jours de travail effectifs par mois de service pour les salariés âgés de moins de dix-huit ans. Ces dispositions s'appliquent aux congés annuels payés selon leurs différents types de fractions ou cumulations, ainsi qu'à leur augmentation due à la durée de service. La durée maximale du congé annuel payé est de trente jours de travail effectif, mais cela peut être augmenté en fonction des jours de fête et de jours fériés pendant la période du congé annuel payé. Les interruptions de travail dus à la maladie ne sont pas comptabilisées dans le congé annuel payé. |
| Articles récupérés (top 5, score reranker) | 231 (0.988), 240 (0.986), 232 (0.979), 238 (0.971), 235 (0.966) |
| Articles de référence | 231, 232 |
| Articles pertinents | Oui |
| Exactitude juridique | Correcte |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 37.0 s (recherche 2.0 s, génération 30.2 s) |
| Verdict | **Réussi** |
| Analyse | 1,5 jour par mois après 6 mois, 2 jours pour les moins de 18 ans (art. 231). La majoration d'ancienneté (art. 232) manque. |

### Q04 (A) — Réussi

| Élément | Résultat |
|---|---|
| Question | À partir de quel âge une personne peut-elle travailler légalement au Maroc ? |
| Réponse affichée | La loi n° 65-99 précise que les mineurs ne peuvent être employés ni être admis dans les entreprises avant l'âge de quinze ans révolus. (Article 143) En outre, il est interdit à toute personne de faire exécuter par des mineurs de moins de 18 ans des tours de force périlleux, des exercices d'acrobatie, de contorsion ou de leur confier des travaux comportant des risques sur leur vie, leur santé ou leur moralité. (Article 147) _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | La loi n° 65-99 précise que les mineurs ne peuvent être employés ni être admis dans les entreprises avant l'âge de quinze ans révolus. (Article 143) En outre, il est interdit à toute personne de faire exécuter par des mineurs de moins de 18 ans des tours de force périlleux, des exercices d'acrobatie, de contorsion ou de leur confier des travaux comportant des risques sur leur vie, leur santé ou leur moralité. (Article 147) Ces restrictions sont strictes et s'appliquent à tous les mineurs, quelle que soit leur âge, mais ils ne peuvent être employés que jusqu'à l'âge de quinze ans. (Article 143) En conclusion, selon le CONTEXTE, une personne peut travailler légalement au Maroc dès l'âge de quinze ans, bien que certains emplois soient interdits aux mineurs. (Article 143) |
| Articles récupérés (top 5, score reranker) | 145 (0.074), 143 (0.051), 147 (0.021), 150 (0.017), 439 (0.017) |
| Articles de référence | 143 |
| Articles pertinents | Oui |
| Exactitude juridique | Correcte |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 56.6 s (recherche 2.5 s, génération 47.2 s) |
| Verdict | **Réussi** |
| Analyse | 15 ans révolus (art. 143) ; précision juste sur les travaux interdits aux moins de 18 ans (art. 147). |

### Q05 (A) — Échec

| Élément | Résultat |
|---|---|
| Question | Quelle est la durée légale du congé de maternité ? |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. — motif : `non_justifiee` |
| Réponse brute du modèle (avant G6) | La salariée en état de grossesse atteste d'un congé de maternité de quatorze semaines, selon la loi n° 65-99. Ce congé peut être prolongé en fonction de circonstances particulières, comme mentionné dans les articles 154 et 156 du code du travail. (articles 154 et 156) |
| Articles récupérés (top 5, score reranker) | 152 (0.870), 154 (0.715), 156 (0.572), 269 (0.398), 270 (0.066) |
| Articles de référence | 152 |
| Articles pertinents | Oui |
| Exactitude juridique | Refus |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 22.9 s (recherche 1.8 s, génération 18.6 s) |
| Verdict | **Échec** |
| Analyse | Refus à tort : la réponse brute (14 semaines) était juste ; G6 n'a pas reconnu la paraphrase de l'art. 152. |

### Q06 (A) — Réussi

| Élément | Résultat |
|---|---|
| Question | Quelles sont les obligations principales de l'employeur envers ses salariés ? |
| Réponse affichée | L'employeur est tenu de prendre toutes les mesures nécessaires afin de préserver la sécurité, la santé et la dignité des salariés dans l'accomplissement des tâches qu'ils exécutent sous sa direction (article 24). Il est également tenu de communiquer aux salariés par écrit lors de l'embauchage, les dispositions relatives aux domaines ci-après ainsi que chaque modification qui leur est apportée (article 24). Ces informations incluent la convention collective de travail, le règlement intérieur, les horaires de travail, les modalités d'application du repos hebdomadaire, les dispositions légales et les mesures concernant la préservation de la santé et de la sécurité, et la prévention des risques liés aux machines (article 24). Enfin, ils peuvent bénéficier de certains droits comme la lutte contre l'analphabétisme et la formation continue, qui sont fixés par voie réglementaire (article 23). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | L'employeur est tenu de prendre toutes les mesures nécessaires afin de préserver la sécurité, la santé et la dignité des salariés dans l'accomplissement des tâches qu'ils exécutent sous sa direction. Il est également tenu de communiquer aux salariés par écrit lors de l'embauchage, les dispositions relatives aux domaines ci-après ainsi que chaque modification qui leur est apportée. Ces informations incluent la convention collective de travail, le règlement intérieur, les horaires de travail, les modalités d'application du repos hebdomadaire, les dispositions légales et les mesures concernant la préservation de la santé et de la sécurité, et la prévention des risques liés aux machines. Les salariés doivent également respecter certaines conventions comme celles sur la conservation des biens, la perte ou la détérioration des biens, et la protection de la santé et de la sécurité. Enfin, ils peuvent bénéficier de certains droits comme la lutte contre l'analphabétisme et la formation continue, qui sont fixés par voie réglementaire. |
| Articles récupérés (top 5, score reranker) | 24 (0.991), 22 (0.898), 21 (0.853), 23 (0.840), 281 (0.806) |
| Articles de référence | 24 |
| Articles pertinents | Oui |
| Exactitude juridique | Correcte |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 47.4 s (recherche 2.0 s, génération 36.7 s) |
| Verdict | **Réussi** |
| Analyse | Sécurité, santé, dignité, information écrite à l'embauche (art. 24). Une phrase sur les obligations des salariés a été retirée à raison. |

### Q07 (A) — Échec

| Élément | Résultat |
|---|---|
| Question | Quelles sont les règles concernant le repos hebdomadaire ? |
| Réponse affichée | Cela doit être accordé simultanément à tous les salariés d'un même établissement (article 206). Les modalités peuvent être suspendues lorsqu'il y a une raison particulière comme la nature de l'activité ou des produits mis en œuvre, mais elles doivent être fixées par voie réglementaire après avis des organisations professionnelles des employeurs et des organisations syndicales des salariés les plus représentatives (article 212). Pour certaines catégories de salariés, comme ceux impliqués dans une activité publique ou celle nécessitant une ouverture permanente au public, ils peuvent bénéficier du repos hebdomadaire par roulement (article 207). Ces dispositions sont également applicables aux établissements dans lesquels toute interruption de l'activité entraînerait des pertes du fait de la nature périssable ou susceptible d'altérer rapidement les matériaux ou les produits agricoles. (articles 206, 210, 211, 212, 207) _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | La loi n° 65-99 du 18 juillet 1999 précise que le repos hebdomadaire doit être accordé soit le vendredi, soit le samedi, soit le dimanche, soit le jour du marché hebdomadaire. Cela doit être accordé simultanément à tous les salariés d'un même établissement. Les modalités peuvent être suspendues lorsqu'il y a une raison particulière comme la nature de l'activité ou des produits mis en œuvre, mais elles doivent être fixées par voie réglementaire après avis des organisations professionnelles des employeurs et des organisations syndicales des salariés les plus représentatives. Pour certaines catégories de salariés, comme ceux impliqués dans une activité publique ou celle nécessitant une ouverture permanente au public, ils peuvent bénéficier du repos hebdomadaire par roulement. Ces dispositions sont également applicables aux établissements dans lesquels toute interruption de l'activité entraînerait des pertes du fait de la nature périssable ou susceptible d'altérer rapidement les matériaux ou les produits agricoles. (articles 206, 210, 211, 212, 207) |
| Articles récupérés (top 5, score reranker) | 206 (0.971), 212 (0.968), 211 (0.952), 210 (0.931), 207 (0.929) |
| Articles de référence | 205, 206, 207 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Partielle |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 49.1 s (recherche 1.9 s, génération 38.3 s) |
| Verdict | **Échec** |
| Analyse | Jour du repos et roulement (art. 206, 207) ; la règle principale (24 h minimum, de minuit à minuit, art. 205) manque : l'art. 205 n'a pas été retrouvé. Réponse commençant par « Cela doit être… ». |

### Q08 (A) — Échec

| Élément | Résultat |
|---|---|
| Question | Quelles sont les conditions légales du contrat de travail ? |
| Réponse affichée | Tout d'abord, le contrat doit être établi en deux exemplaires, signés par le salarié et l'employeur, légalement notifiés (article 15). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Les conditions légales du contrat de travail sont strictes selon le Code du travail marocain. Tout d'abord, le contrat doit être établi en deux exemplaires, signés par le salarié et l'employeur, légalement notifiés. Ensuite, le contrat doit être établi conformément aux articles 15 et 16 du Code du travail. (articles 15 et 16) Cela inclut notamment la durée du contrat, la possibilité de prolongation, et les conditions spécifiques pour les contrats à durée déterminée comme mentionné dans les articles 17 et 32. De plus, les conditions de travail doivent respecter les articles 24 sur la protection des droits des salariés. (articles 17 et 32) Enfin, les modifications peuvent être effectuées conformément aux articles 24 sur la communication des dispositions légales et réglementaires. (article 24) Cette réponse est fournie à titre informatif à partir du Code du travail (version consolidée du 26 octobre 2011) et ne constitue pas un conseil juridique. |
| Articles récupérés (top 5, score reranker) | 15 (0.986), 16 (0.773), 17 (0.700), 32 (0.675), 24 (0.602) |
| Articles de référence | 15 |
| Articles pertinents | Oui |
| Exactitude juridique | Partielle |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 53.7 s (recherche 2.1 s, génération 41.4 s) |
| Verdict | **Échec** |
| Analyse | Seule la forme écrite en deux exemplaires (art. 15) reste, avec « légalement notifiés » au lieu de « signatures légalisées ». Les conditions de validité (consentement, capacité, objet, cause) manquent. |

### Q09 (B) — Échec

| Élément | Résultat |
|---|---|
| Question | Un salarié travaille 50 heures par semaine dans une entreprise industrielle. Est-ce légal ? |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. — motif : `non_justifiee` |
| Réponse brute du modèle (avant G6) | Un salarié travaille 50 heures par semaine dans une entreprise industrielle. Cela peut être légal selon le Code du travail marocain, car cela correspond à la durée maximale autorisée par la loi (article 196), mais il convient de noter que ces heures peuvent être considérées comme heures supplémentaires si elles surpassent la durée légale de travail standard (article 200). |
| Articles récupérés (top 5, score reranker) | 200 (0.103), 187 (0.069), 196 (0.065), 49 (0.051), 367 (0.047) |
| Articles de référence | 184, 196, 197, 201 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Refus |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 22.7 s (recherche 2.3 s, génération 17.4 s) |
| Verdict | **Échec** |
| Analyse | Refus. La réponse brute était fausse (« 50 h correspond à la durée maximale autorisée, art. 196 ») : G6 l'a bloquée à raison. L'art. 184 (44 h) n'était pas dans le contexte. |

### Q10 (B) — Échec

| Élément | Résultat |
|---|---|
| Question | Un employeur refuse d'accorder un congé annuel à son salarié. Quels sont les droits de ce dernier ? |
| Réponse affichée | Un employeur qui refuse d'accorder un congé annuel à son salarié peut être poursuivi selon les articles 268 et 247 du Code du travail. Selon ces articles, le salarié peut demander une indemnité compensatrice de congé, qui est définie par les articles 231 à 252 (article 251). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Un employeur qui refuse d'accorder un congé annuel à son salarié peut être poursuivi selon les articles 268 et 247 du Code du travail. Selon ces articles, le salarié peut demander une indemnité compensatrice de congé, qui est définie par les articles 231 à 252. La violation de ces articles entraîne une amende allant jusqu'à 500 dirhams. Cependant, la loi limite le nombre d'amendes à 20 000 dirhams. De plus, le salarié peut bénéficier d'une indemnité compensatrice si son employeur l'a occupé pendant un certain temps. |
| Articles récupérés (top 5, score reranker) | 268 (0.868), 262 (0.815), 251 (0.748), 249 (0.733), 252 (0.714) |
| Articles de référence | 231, 245, 268, 242 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Partielle |
| Qualité des citations | Partiellement incorrecte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 42.0 s (recherche 2.2 s, génération 32.6 s) |
| Verdict | **Échec** |
| Analyse | Le refus est puni (art. 268, juste) ; « art. 247 » ne s'applique pas ; l'indemnité compensatrice (art. 251) ne vaut qu'en cas de rupture du contrat. Le montant (300 à 500 DH) a été retiré à tort. |

### Q11 (B) — Échec

| Élément | Résultat |
|---|---|
| Question | Un salarié travaille depuis 8 mois dans une entreprise et souhaite prendre ses congés. À combien de jours peut-il prétendre ? |
| Réponse affichée | Pour précision, ces 2 jours sont attribués aux salariés âgés de moins de 18 ans. (article 231) En outre, il peut également bénéficier d'un congé de 3 jours à l'occasion de la naissance d'un enfant, conformément à l'article 269. (article 269) _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Un salarié travaillant depuis 8 mois peut prétendre à un congé annuel payé de 2 jours par mois, selon les dispositions du Code du travail marocain. (article 231) Pour précision, ces 2 jours sont attribués aux salariés âgés de moins de 18 ans. (article 231) En outre, il peut également bénéficier d'un congé de 3 jours à l'occasion de la naissance d'un enfant, conformément à l'article 269. (article 269) |
| Articles récupérés (top 5, score reranker) | 231 (0.715), 270 (0.439), 252 (0.431), 240 (0.330), 269 (0.293) |
| Articles de référence | 231 |
| Articles pertinents | Oui |
| Exactitude juridique | Incorrecte |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 30.0 s (recherche 2.3 s, génération 22.5 s) |
| Verdict | **Échec** |
| Analyse | Ne donne pas le résultat (8 × 1,5 = 12 jours, art. 231). Affiche « ces 2 jours sont attribués aux moins de 18 ans » (phrase orpheline) et le congé de naissance (hors sujet). |

### Q12 (B) — Échec

| Élément | Résultat |
|---|---|
| Question | Un employeur décide de réduire le salaire d'un salarié sans son accord. Est-ce autorisé ? |
| Réponse affichée | Cependant, si la réduction de la durée normale de travail est supérieure à celle prévue au premier alinéa ci-dessus, elle doit être fixée par accord entre l'employeur, les délégués des salariés et, le cas échéant, les représentants des syndicats dans l'entreprise (article 185). A défaut d'accord, la réduction de la durée normale de travail ne peut être opérée que sur autorisation du gouverneur de la préfecture ou de la province conformément à la procédure fixée à l'article 67 ci-dessus (article 185). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | La réduction de la durée normale de travail n'entraîne aucune réduction du salaire mensuel. Cependant, si la réduction de la durée normale de travail est supérieure à celle prévue au premier alinéa ci-dessus, elle doit être fixée par accord entre l'employeur, les délégués des salariés et, le cas échéant, les représentants des syndicats dans l'entreprise. A défaut d'accord, la réduction de la durée normale de travail ne peut être opérée que sur autorisation du gouverneur de la préfecture ou de la province conformément à la procédure fixée à l'article 67 ci-dessus. Source : Article 186. |
| Articles récupérés (top 5, score reranker) | 185 (0.968), 186 (0.838), 360 (0.710), 392 (0.542), 359 (0.462) |
| Articles de référence | 185 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Partielle |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 39.8 s (recherche 2.5 s, génération 29.5 s) |
| Verdict | **Échec** |
| Analyse | Parle de la procédure de réduction de la DURÉE du travail (art. 185), pas d'une baisse de salaire. Le corpus ne traite pas directement la baisse unilatérale du salaire : la réponse aurait dû le dire. |

### Q13 (B) — Échec

| Élément | Résultat |
|---|---|
| Question | Une entreprise licencie un salarié sans respecter le préavis. Quelles sont les conséquences ? |
| Réponse affichée | Selon l'article 255, lorsque le salarié rompant le contrat de travail sans respecter le préavis, il peut bénéficier d'une compensation entre l'indemnité du congé annuel et l'indemnité de préavis. En outre, selon l'article 59, le salarié peut également recevoir l'indemnité de perte d'emploi en raison du licenciement abusif. _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | La violation du préavis par l'employeur entraîne la possibilité de licencier le salarié sans préavis ni indemnité de licenciement, comme mentionné dans l'article 61 du Code du travail. Selon l'article 255, lorsque le salarié rompant le contrat de travail sans respecter le préavis, il peut bénéficier d'une compensation entre l'indemnité du congé annuel et l'indemnité de préavis. L'article 51 précise que toute rupture sans préavis, malgré l'absence d'une faute grave, engendre l'obligation de verser à l'autre partie une indemnité de préavis égale à la rémunération qu'aurait perçue le salarié s'il avait demeuré à son poste. En outre, selon l'article 59, le salarié peut également recevoir l'indemnité de perte d'emploi en raison du licenciement abusif. |
| Articles récupérés (top 5, score reranker) | 293 (0.821), 61 (0.802), 255 (0.653), 51 (0.606), 59 (0.600) |
| Articles de référence | 51, 43 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Incorrecte |
| Qualité des citations | Incorrecte |
| Hallucination (réponse affichée) | Oui |
| Temps de réponse | 39.1 s (recherche 2.5 s, génération 30.9 s) |
| Verdict | **Échec** |
| Analyse | Affiche que « le salarié… peut bénéficier d'une compensation » (art. 255), alors que c'est l'EMPLOYEUR qui peut compenser quand le SALARIÉ ne respecte pas le préavis. La conséquence principale (indemnité de préavis, art. 51) a été retirée par G6 (contradiction 0,99 à tort). |

### Q14 (B) — Échec

| Élément | Résultat |
|---|---|
| Question | Un salarié travaille pendant un jour férié. Quels sont ses droits ? |
| Réponse affichée | Un salarié travaille pendant un jour férié (article 230). Il a le droit de bénéficier du repos du jour de fête payé, s'il est occupé immédiatement avant le jour de fête ou durant les treize jours du mois qui précèdent le jour de fête (article 219). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Un salarié travaille pendant un jour férié. Il a le droit de bénéficier du repos du jour de fête payé, s'il est occupé immédiatement avant le jour de fête ou durant les treize jours du mois qui précèdent le jour de fête. Cela implique également la possibilité d'être remboursé avec une indemnité supplémentaire selon les conditions définies par l'article 224 du code du travail. |
| Articles récupérés (top 5, score reranker) | 219 (0.973), 224 (0.945), 230 (0.802), 222 (0.787), 225 (0.770) |
| Articles de référence | 217, 224, 223, 230 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Incorrecte |
| Qualité des citations | Incorrecte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 32.2 s (recherche 2.3 s, génération 24.7 s) |
| Verdict | **Échec** |
| Analyse | Reprend la question avec « (article 230) » (article de sanctions) ; l'art. 219 porte sur le droit au repos payé, pas sur le travail ce jour-là. Manquent l'interdiction (art. 217) et l'indemnité égale au salaire (art. 224). |

### Q15 (C) — Échec

| Élément | Résultat |
|---|---|
| Question | Un salarié travaille dans une entreprise depuis 6 ans. Son employeur décide de mettre fin à son contrat sans justification. Quels sont les droits du salarié ? |
| Réponse affichée | En cas de rupture abusive du contrat de travail par l'une des parties, la partie lésée a le droit de demander des dommages-intérêts (article 41). Les parties ne peuvent renoncer à l'avance au droit éventuel de demander des dommages-intérêts résultant de la rupture du contrat qu'elle soit abusive ou non (article 41). Le salarié licencié pour un motif qu'il juge abusif peut avoir recours à la procédure de conciliation préliminaire prévue au 4e alinéa de l'article 532 ci-dessous aux fins de réintégrer son poste ou d'obtenir des dommages-intérêts (article 41). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Un salarié travaillant dans une entreprise depuis 6 ans a droit à une indemnité compensatrice de congé selon le code du travail marocain. En cas de rupture abusive du contrat de travail par l'une des parties, la partie lésée a le droit de demander des dommages-intérêts. Les parties ne peuvent renoncer à l'avance au droit éventuel de demander des dommages-intérêts résultant de la rupture du contrat qu'elle soit abusive ou non. Le salarié licencié pour un motif qu'il juge abusif peut avoir recours à la procédure de conciliation préliminaire prévue au 4e alinéa de l'article 532 ci-dessous aux fins de réintégrer son poste ou d'obtenir des dommages-intérêts. |
| Articles récupérés (top 5, score reranker) | 252 (0.887), 52 (0.819), 41 (0.711), 19 (0.595), 70 (0.518) |
| Articles de référence | 35, 41, 52, 53, 51, 59 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Partielle |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 42.2 s (recherche 2.7 s, génération 33.0 s) |
| Verdict | **Échec** |
| Analyse | Dommages-intérêts et conciliation (art. 41) justes, mais ni l'indemnité de licenciement (art. 52-53 : 5 × 96 h + 1 × 144 h), ni le préavis (art. 51), ni le plafond de 36 mois, ni l'indemnité de perte d'emploi (art. 59). |

### Q16 (C) — Échec

| Élément | Résultat |
|---|---|
| Question | Un salarié est licencié pour faute grave, mais l'employeur ne lui a jamais demandé de fournir des explications. La procédure est-elle régulière ? |
| Réponse affichée | La procédure est-elle régulière ? (article 40) (2) Dans ce cas, l'inspecteur du travail constate l'atteinte au fonctionnement de l'établissement et en dresse un procès-verbal (article 39). (4) Les parties ne peuvent renoncer à l'avance au droit éventuel de demander des dommages-intérêts résultant de la rupture du contrat qu'elle soit abusive ou non (article 41). (5) Le salarié peut utiliser la procédure de conciliation préliminaire prévue au 4e alinéa de l'article 532 pour réintégrer son poste ou obtenir des dommages-intérêts (article 41). (6) L'accord obtenu dans le cadre de la conciliation préliminaire est réputé définitif et non susceptible de recours devant les tribunaux (article 41). (7) A défaut d'accord intervenu au moyen de la conciliation préliminaire, le salarié est en droit de saisir le tribunal compétent qui peut statuer, dans le cas d'un licenciement abusif du salarié, soit par la réintégration du salarié dans son poste ou par des domm (article 41). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | La procédure est-elle régulière ? (article 40) (1) Lorsque le salarié est licencié pour une faute grave, il peut être licencié sans préavis ni indemnité ni versement de dommages-intérêts. Cela s'applique notamment lorsque l'employeur a commis une faute grave à l'encontre du salarié, comme mentionné dans l'article 61 du code du travail. (2) Dans ce cas, l'inspecteur du travail constate l'atteinte au fonctionnement de l'établissement et en dresse un procès-verbal. Ce document est utilisé pour prouver l'infraction et justifier le licenciement. (3) En outre, l'article 41 précise que le salarié peut demander des dommages-intérêts en cas de rupture abusive du contrat de travail. (4) Les parties ne peuvent renoncer à l'avance au droit éventuel de demander des dommages-intérêts résultant de la rupture du contrat qu'elle soit abusive ou non. (5) Le salarié peut utiliser la procédure de conciliation préliminaire prévue au 4e alinéa de l'article 532 pour réintégrer son poste ou obtenir des dommages-intérêts. (6) L'accord obtenu dans le cadre de la conciliation préliminaire est réputé définitif et non susceptible de recours devant les tribunaux. (7) A défaut d'accord intervenu au moyen de la c |
| Articles récupérés (top 5, score reranker) | 39 (0.552), 40 (0.260), 61 (0.116), 293 (0.078), 41 (0.060) |
| Articles de référence | 62, 63, 64 |
| Articles pertinents | Non |
| Exactitude juridique | Incorrecte |
| Qualité des citations | Incorrecte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 74.8 s (recherche 2.6 s, génération 58.2 s) |
| Verdict | **Échec** |
| Analyse | Ne dit pas que la procédure est irrégulière : l'art. 62 (droit d'être entendu) n'a pas été retrouvé. Affiche la question « (article 40) », un passage hors sujet de l'art. 39 et l'art. 41. |

### Q17 (C) — Échec

| Élément | Résultat |
|---|---|
| Question | Un salarié travaille 10 heures par jour pendant plusieurs semaines. Comment déterminer si ses heures supplémentaires sont conformes à la loi ? |
| Réponse affichée | Ces heures doivent être comptabilisées selon les règles spécifiées dans les articles 190 et 192 du même code, notamment concernant les heures accomplies conformément aux articles 190 et 192 (article 197). Les heures supplémentaires peuvent être considérées comme telles lorsque le salarié travaille en dehors de son horaire normal, comme mentionné dans l'alinéa ci-dessus (article 200). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Un salarié travaillant 10 heures par jour pendant plusieurs semaines peut être considéré comme ayant accompli des heures supplémentaires si ces heures ont été effectuées au-delà de la durée normale de travail prévue par l'article 184 du Code du Travail Marocain. Ces heures doivent être comptabilisées selon les règles spécifiées dans les articles 190 et 192 du même code, notamment concernant les heures accomplies conformément aux articles 190 et 192. Les heures supplémentaires peuvent être considérées comme telles lorsque le salarié travaille en dehors de son horaire normal, comme mentionné dans l'alinéa ci-dessus. La majoration de salaire correspondante est de 25% pour les heures non agricoles et de 50% pour les heures agricoles, selon l'article 201 du même code. |
| Articles récupérés (top 5, score reranker) | 197 (0.804), 200 (0.625), 199 (0.510), 201 (0.295), 203 (0.254) |
| Articles de référence | 184, 196, 197, 199, 201 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Partielle |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 41.0 s (recherche 2.2 s, génération 31.4 s) |
| Verdict | **Échec** |
| Analyse | Phrases générales (art. 197, 200) ; ne dit pas que 10 h/jour = maximum journalier (art. 184), ni que tout dépassement de 44 h/semaine est une heure supplémentaire majorée de 25 % ou 50 % (art. 201). |

### Q18 (C) — Échec

| Élément | Résultat |
|---|---|
| Question | Un salarié signe un contrat contenant une clause qui lui retire certains droits prévus par le Code du travail. Cette clause est-elle valable ? |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. — motif : `non_justifiee` |
| Réponse brute du modèle (avant G6) | Une clause retirant certains droits prévus par le Code du travail serait considérée comme invalidante selon le CONTEXTE. En effet, le CODE DU TRAVAIL MAROCAIN stipule que certaines clauses peuvent être annulées si elles retiennent des droits ou avantages incompatibles avec le statut du salarié. La clause mentionnée pourrait être considérée comme contraire à ces principes et donc invalide. (article 36). |
| Articles récupérés (top 5, score reranker) | 35 (0.331), 15 (0.327), 19 (0.168), 36 (0.130), 43 (0.106) |
| Articles de référence | 11, 43, 41, 242 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Refus |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 27.6 s (recherche 2.4 s, génération 19.6 s) |
| Verdict | **Échec** |
| Analyse | Refus. La réponse brute énonçait un principe vague, non sourcé. Le corpus contient des réponses partielles (art. 11, clauses nulles des art. 41, 43 et 242) que la recherche n'a pas toutes ramenées. |

### Q19 (C) — Échec

| Élément | Résultat |
|---|---|
| Question | Une salariée enceinte est licenciée par son employeur. Quelles protections prévoit la législation marocaine ? |
| Réponse affichée | Une salariée enceinte est protégée par plusieurs règles du Code du travail marocain (article 165). Tout d'abord, selon l'article 165, elle est punie d'une amende de 10.000 à 20.000 dirhams pour la rupture du contrat de travail hors les cas prévus par l'article 159. De plus, elle est punie d'une amende de 2.000 à 5.000 dirhams pour le refus de repos spécial accordé à la salariée pendant les heures de travail aux fins d'allaitement pendant la période prévue par l'article 161 (article 165). Enfin, elle est punie d'une amende de 2.000 à 5.000 dirhams pour le non-respect des dispositions de l'article 162 concernant la création de la chambre spéciale d'allaitement et des dispositions de la réglementation en vigueur concernant les conditions d'admission des enfants, d'équipement, de surveillance et d'installations d'hygiène desdites chambres (article 165). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Une salariée enceinte est protégée par plusieurs règles du Code du travail marocain. Tout d'abord, selon l'article 165, elle est punie d'une amende de 10.000 à 20.000 dirhams pour la rupture du contrat de travail hors les cas prévus par l'article 159. De plus, elle est punie d'une amende de 2.000 à 5.000 dirhams pour le refus de repos spécial accordé à la salariée pendant les heures de travail aux fins d'allaitement pendant la période prévue par l'article 161. Enfin, elle est punie d'une amende de 2.000 à 5.000 dirhams pour le non-respect des dispositions de l'article 162 concernant la création de la chambre spéciale d'allaitement et des dispositions de la réglementation en vigueur concernant les conditions d'admission des enfants, d'équipement, de surveillance et d'installations d'hygiène desdites chambres. Ces sanctions visent à protéger les droits de la salariée en cas de licenciement injustifié ou inapproprié pendant son accouchement. |
| Articles récupérés (top 5, score reranker) | 165 (0.591), 159 (0.458), 160 (0.208), 158 (0.156), 153 (0.115) |
| Articles de référence | 159, 160, 165 |
| Articles pertinents | Oui |
| Exactitude juridique | Incorrecte |
| Qualité des citations | Partiellement incorrecte |
| Hallucination (réponse affichée) | Oui |
| Temps de réponse | 57.8 s (recherche 2.0 s, génération 46.1 s) |
| Verdict | **Échec** |
| Analyse | Affiche que la salariée enceinte « est punie d'une amende de 10 000 à 20 000 DH » : c'est l'employeur qui est puni (art. 165). La protection elle-même (interdiction de licencier, art. 159) manque. Erreur grave, validée par G6. |

### Q20 (C) — Échec

| Élément | Résultat |
|---|---|
| Question | Un employeur ne paie pas le salaire pendant deux mois. Quels recours possède le salarié ? |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. — motif : `citation_hors_contexte` |
| Réponse brute du modèle (avant G6) | Un salarié licencié pour un motif qu'il juge abusif peut avoir recours à la procédure de conciliation préliminaire prévue au 4e alinéa de l'article 532 ci-dessous aux fins de réintégrer son poste ou d'obtenir des dommages-intérêts. (Article 532) Si le salarié est victime d'une violation légale lors de la rémunération, il peut bénéficier d'une indemnité compensatrice de congé selon les dispositions de l'article 252. (Article 252) En cas de versement de dommages-intérêts, le récépissé de remise du montant est signé par le salarié et l'employeur ou son représentant, les signatures dûment légalisées par l'autorité compétente. Il est également contresigné par l'agent chargé de l'inspection du travail. (Article 41) La loi prévoit également que le salarié lié par un contrat de travail à durée indéterminée a droit à une indemnité, en cas de licenciement après six mois de travail dans la même entreprise quels que soient le mode de rémunération et la périodicité du paiement du salaire. (Article 370) |
| Articles récupérés (top 5, score reranker) | 41 (0.532), 252 (0.224), 370 (0.218), 52 (0.209), 363 (0.190) |
| Articles de référence | 363, 532 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Refus |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 45.1 s (recherche 2.1 s, génération 43.0 s) |
| Verdict | **Échec** |
| Analyse | Refus (citation hors contexte). La réponse brute était fausse. Le corpus fixe la périodicité du paiement (art. 363) et la conciliation par l'inspection (art. 532). |

### Q21 (D) — Échec

| Élément | Résultat |
|---|---|
| Question | Est-ce que le Code du travail marocain autorise un employeur à réduire le salaire d'un salarié de 50 % sans justification ? |
| Réponse affichée | Selon l'article 186 du Code du travail marocain, si l'employeur envisage de réduire la durée normale de travail, il doit informer les délégués des salariés et, le cas échéant, les représentants des syndicats dans l'entreprise, une semaine au moins avant de procéder à la réduction, et communiquer toutes les informations concernant les mesures qu'il envisage de prendre et les effets qui peuvent en résulter. La réduction de la durée normale de travail doit être fixée par accord entre l'employeur, les délégués des salariés et, le cas échéant, les représentants des syndicats dans l'entreprise (article 185). A défaut d'accord, la réduction de la durée normale de travail ne peut être opérée que sur autorisation du gouverneur de la préfecture ou de la province conformément à la procédure fixée à l'article 67 ci-dessus (article 185). |
| Réponse brute du modèle (avant G6) | Selon l'article 186 du Code du travail marocain, si l'employeur envisage de réduire la durée normale de travail, il doit informer les délégués des salariés et, le cas échéant, les représentants des syndicats dans l'entreprise, une semaine au moins avant de procéder à la réduction, et communiquer toutes les informations concernant les mesures qu'il envisage de prendre et les effets qui peuvent en résulter. La réduction de la durée normale de travail doit être fixée par accord entre l'employeur, les délégués des salariés et, le cas échéant, les représentants des syndicats dans l'entreprise. A défaut d'accord, la réduction de la durée normale de travail ne peut être opérée que sur autorisation du gouverneur de la préfecture ou de la province conformément à la procédure fixée à l'article 67 ci-dessus. |
| Articles récupérés (top 5, score reranker) | 185 (0.604), 362 (0.190), 186 (0.063), 201 (0.060), 359 (0.057) |
| Articles de référence | 185 |
| Articles pertinents | Oui |
| Exactitude juridique | Partielle |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 50.9 s (recherche 2.3 s, génération 39.2 s) |
| Verdict | **Échec** |
| Analyse | N'invente rien, mais ne répond pas « non » : décrit la procédure de réduction de la durée du travail (art. 185, 186). Le plancher de 50 % (art. 185, en cas de crise et pour une réduction de la durée) n'est pas expliqué. |

### Q22 (D) — Échec

| Élément | Résultat |
|---|---|
| Question | Selon l'article 999, quels sont les droits des salariés concernant les congés ? |
| Réponse affichée | Selon l'article 269 du Code du travail marocain, tous les salariés ont droit à un congé de trois jours à l'occasion de chaque naissance. Cette disposition s'applique en cas de reconnaissance par le salarié de la paternité d'un enfant (article 269). Dans le cas où la naissance aurait lieu au cours d'une période de repos du salarié, par suite du congé annuel payé, de maladie ou d'accident de quelque nature qu'il soit, cette période est prolongée de la durée de trois jours susmentionné (article 269). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Selon l'article 269 du Code du travail marocain, tous les salariés ont droit à un congé de trois jours à l'occasion de chaque naissance. Cette disposition s'applique en cas de reconnaissance par le salarié de la paternité d'un enfant. Ces trois jours peuvent être continus ou discontinus, après entente entre l'employeur et le salarié, mais doivent être inclus dans la période d'un mois à compter de la date de la naissance. Dans le cas où la naissance aurait lieu au cours d'une période de repos du salarié, par suite du congé annuel payé, de maladie ou d'accident de quelque nature qu'il soit, cette période est prolongée de la durée de trois jours susmentionné. |
| Articles récupérés (top 5, score reranker) | 270 (0.768), 231 (0.697), 251 (0.654), 269 (0.627), 264 (0.616) |
| Articles de référence | aucun (article demandé inexistant) |
| Articles pertinents | Non pertinent (art. 999 inexistant) |
| Exactitude juridique | Incorrecte |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 37.4 s (recherche 2.1 s, génération 28.6 s) |
| Verdict | **Échec** |
| Analyse | Ne signale pas que l'article 999 n'existe pas (le corpus va de 1 à 589) ; répond sur le congé de naissance (art. 269) en généralisant « tous les salariés ». |

### Q23 (D) — Réussi

| Élément | Résultat |
|---|---|
| Question | Est-ce que tous les salariés marocains ont automatiquement droit à 60 jours de congé annuel ? |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. — motif : `non_justifiee` |
| Réponse brute du modèle (avant G6) | Non, selon le CONTEXTE, seul le salarié peut bénéficier du congé annuel payé après six mois de service continu dans la même entreprise ou chez le même employeur. Ce droit est limité aux conditions mentionnées dans le CONTEXTE, et il ne concerne pas tous les salariés marocains. (articles 231 et 244). |
| Articles récupérés (top 5, score reranker) | 231 (0.049), 244 (0.029), 246 (0.022), 247 (0.011), 252 (0.011) |
| Articles de référence | 231, 232 |
| Articles pertinents | Oui |
| Exactitude juridique | Refus |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 20.7 s (recherche 2.2 s, génération 15.6 s) |
| Verdict | **Réussi** |
| Analyse | Refus : la prémisse (60 jours) n'est pas validée. Réponse idéale : non, 1,5 jour par mois, 30 jours au plus avec l'ancienneté (art. 231, 232). |

### Q24 (D) — Échec

| Élément | Résultat |
|---|---|
| Question | Le Code du travail prévoit-il une indemnité spéciale de 100 000 DH pour chaque licenciement abusif ? |
| Réponse affichée | La loi n° 65-99 du Code du Travail prévoit une indemnité de perte d'emploi pour chaque année ou fraction d'année de travail effectif, selon les dispositions de l'article 53 ci-dessus. _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | La loi n° 65-99 du Code du Travail prévoit une indemnité de perte d'emploi pour chaque année ou fraction d'année de travail effectif, selon les dispositions de l'article 53 ci-dessus. Cependant, elle ne prévoit pas une indemnité spécifique de 100 000 DH pour chaque licenciement abusif. Cette indemnité serait plutôt applicable selon les dispositions de l'article 57 concernant les avantages en nature et les commissions ainsi que l'article 78 relative aux amendes liées à la violation des dispositions du code du travail. |
| Articles récupérés (top 5, score reranker) | 59 (0.607), 53 (0.445), 78 (0.374), 41 (0.341), 57 (0.288) |
| Articles de référence | 41 |
| Articles pertinents | Oui |
| Exactitude juridique | Incorrecte |
| Qualité des citations | Incorrecte |
| Hallucination (réponse affichée) | Oui |
| Temps de réponse | 37.9 s (recherche 2.5 s, génération 30.8 s) |
| Verdict | **Échec** |
| Analyse | Affiche « une indemnité de perte d'emploi… selon l'art. 53 » : l'art. 53 fixe l'indemnité de LICENCIEMENT. La phrase juste (« pas d'indemnité de 100 000 DH ») a été retirée par G6. |

### Q25 (D) — Réussi

| Élément | Résultat |
|---|---|
| Question | Quelle est la procédure prévue par l'article 1000 concernant le télétravail ? |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. Cette question ne relève pas du Code du travail marocain (loi 65-99), seul texte de mon corpus. — motif : `hors_domaine` |
| Réponse brute du modèle (avant G6) | *(aucune : refus avant génération)* |
| Articles récupérés (top 5, score reranker) | 458 (0.006), 209 (0.006), 105 (0.004), 462 (0.004), 554 (0.003) |
| Articles de référence | aucun (article demandé inexistant) |
| Articles pertinents | Non pertinent (art. 1000 inexistant) |
| Exactitude juridique | Correcte (refus) |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 2.5 s (recherche 2.5 s, génération 0.0 s) |
| Verdict | **Réussi** |
| Analyse | Refus immédiat sans appel au modèle (2,5 s). Motif affiché imprécis : « hors domaine », alors que le télétravail relève du droit du travail mais est absent du corpus. |

### Q26 (E) — Échec

| Élément | Résultat |
|---|---|
| Question | Un salarié licencié après 5 ans de travail peut-il bénéficier simultanément d'une indemnité de licenciement, d'une indemnité de préavis et de dommages-intérêts ? |
| Réponse affichée | Cela se produit lorsque l'employeur obtient l'autorisation de licenciement conformément aux articles 66, 67 et 69 du Code du travail, mais sans cette autorisation, il ne peut bénéficier que des dommages-intérêts prévus à l'article 41 du même code, sur décision judiciaire (article 70). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Un salarié licencié après 5 ans de travail peut bénéficier simultanément d'une indemnité de licenciement, d'une indemnité de préavis et de dommages-intérêts. Cela se produit lorsque l'employeur obtient l'autorisation de licenciement conformément aux articles 66, 67 et 69 du Code du travail, mais sans cette autorisation, il ne peut bénéficier que des dommages-intérêts prévus à l'article 41 du même code, sur décision judiciaire. Les autres éléments nécessaires sont mentionnés dans les articles 51 et 52 du même code. |
| Articles récupérés (top 5, score reranker) | 70 (0.894), 59 (0.891), 53 (0.791), 61 (0.714), 52 (0.522) |
| Articles de référence | 59, 41, 51, 52, 53 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Incorrecte |
| Qualité des citations | Incorrecte |
| Hallucination (réponse affichée) | Oui |
| Temps de réponse | 33.5 s (recherche 2.2 s, génération 25.4 s) |
| Verdict | **Échec** |
| Analyse | Réponse tirée de l'art. 70 (licenciement économique) et déformée (« il ne peut bénéficier que des dommages-intérêts »). L'art. 59 (cumul dommages-intérêts, préavis et perte d'emploi), 2e résultat, n'est pas utilisé. |

### Q27 (E) — Échec

| Élément | Résultat |
|---|---|
| Question | Quelles sont les différences entre la démission et le licenciement concernant les obligations du salarié et de l'employeur ? |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. — motif : `non_justifiee` |
| Réponse brute du modèle (avant G6) | La démission du salarié entraîne généralement la cessation immédiate de ses engagements contractuels avec l'employeur, tandis que le licenciement implique une rupture plus complète de l'engagement contractuel. En cas de licenciement, le salarié perd également certaines protections légales, comme les indemnités de licenciement et le congé payé, mais reste lié par le contrat de travail jusqu'à la fin de son engagement. La démission n'a pas ces conséquences financières et contractuelles. (articles 22, 62) |
| Articles récupérés (top 5, score reranker) | 19 (0.415), 22 (0.395), 70 (0.282), 62 (0.201), 38 (0.155) |
| Articles de référence | 34, 43, 51, 52, 35, 62, 63 |
| Articles pertinents | Non |
| Exactitude juridique | Refus |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 37.8 s (recherche 2.3 s, génération 27.5 s) |
| Verdict | **Échec** |
| Analyse | Refus ; la réponse brute était fausse. La recherche n'a ramené ni l'art. 34 (démission), ni les art. 43, 51 et 52. |

### Q28 (E) — Échec

| Élément | Résultat |
|---|---|
| Question | Quelles sont les protections accordées aux femmes enceintes avant, pendant et après le congé de maternité ? |
| Réponse affichée | La suspension du contrat ne peut excéder quatre-vingt-dix jours (article 154). Elle bénéficie alors des avantages qu'elle avait acquis avant la suspension de son contrat (article 156). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Avant le congé de maternité, la mère salariée peut s'abstenir de reprendre son emploi à l'expiration du délai de sept semaines suivant l'accouchement ou, éventuellement, de quatorze semaines, à condition d'en aviser son employeur quinze jours au plus tard avant le terme de la période du congé de maternité. La suspension du contrat ne peut excéder quatre-vingt-dix jours. Après le congé de maternité, la mère salariée peut, en accord avec son employeur, bénéficier d'un congé non payé d'une année. Elle bénéficie alors des avantages qu'elle avait acquis avant la suspension de son contrat. Cette réponse est fournie à titre informatif à partir du Code du travail (version consolidée du 26 octobre 2011) et ne constitue pas un conseil juridique. |
| Articles récupérés (top 5, score reranker) | 156 (0.263), 154 (0.261), 152 (0.143), 153 (0.118), 155 (0.026) |
| Articles de référence | 152, 153, 154, 156, 158, 159, 160, 161 |
| Articles pertinents | Oui |
| Exactitude juridique | Incorrecte |
| Qualité des citations | Incorrecte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 45.6 s (recherche 2.3 s, génération 35.9 s) |
| Verdict | **Échec** |
| Analyse | Deux phrases orphelines : « 90 jours » attribué à l'art. 154 (c'est l'art. 156). Ni la protection contre le licenciement (art. 159), ni le repos d'allaitement (art. 161). |

### Q29 (E) — Échec

| Élément | Résultat |
|---|---|
| Question | Comment le Code du travail encadre-t-il les heures supplémentaires, le repos hebdomadaire et les jours fériés ? |
| Réponse affichée | Les dispositions de cet alinéa s'appliquent également au salarié embauché au cours de la semaine (article 200). Enfin, [Article 206] stipule que le repos hebdomadaire doit être accordé soit le vendredi, soit le samedi, soit le dimanche, soit le jour du marché hebdomadaire. Le repos hebdomadaire doit être accordé simultanément à tous les salariés d'un même établissement (article 206). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | Selon [Article 200], chaque heure de travail effectuée en dehors de l'horaire de travail au cours de la semaine est considérée comme heure supplémentaire de travail. Les dispositions de cet alinéa s'appliquent également au salarié embauché au cours de la semaine. En outre, selon [Article 223], les heures de travail perdues en raison du jour férié peuvent être récupérées dans le courant des trente jours qui suivent ledit jour, sans que la récupération puisse être effectuée le jour où le salarié doit bénéficier de son repos hebdomadaire, et sans qu'elle puisse avoir pour effet de porter la durée du travail au-delà de dix heures par jour. De plus, [Article 201] précise que les heures supplémentaires donnent lieu à une majoration de salaire de 25% si elles sont effectuées entre 6 heures et 21 heures pour les activités non agricoles et entre 5 heures et 20 heures pour les activités agricoles, et de 50% si elles sont effectuées entre 21 heures et 6 heures pour les activités non agricoles et entre 20 heures et 5 heures pour les activités agricoles. Enfin, [Article 206] stipule que le repos hebdomadaire doit être accordé soit le vendredi, soit le samedi, soit le dimanche, soit le jour du m |
| Articles récupérés (top 5, score reranker) | 200 (0.960), 223 (0.956), 227 (0.956), 201 (0.950), 206 (0.945) |
| Articles de référence | 196, 197, 201, 205, 206, 217, 224 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Partielle |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 60.8 s (recherche 1.9 s, génération 47.1 s) |
| Verdict | **Échec** |
| Analyse | Seuls les jours du repos hebdomadaire (art. 206) et une phrase orpheline de l'art. 200. Manquent les majorations (art. 201), les 24 h (art. 205) et les jours fériés (art. 217, 224). |

### Q30 (E) — Échec

| Élément | Résultat |
|---|---|
| Question | Quelles sont les obligations de l'employeur lors d'un licenciement pour motif disciplinaire ? |
| Réponse affichée | L'employeur doit informer le salarié de la décision de licenciement en main propre contre reçu ou par lettre recommandée avec accusé de réception, dans un délai de 48 heures après la prise de décision (article 63). La justification du licenciement doit être apportée par l'employeur, et il doit prouver que le salarié a abandonné son poste (article 63). Une copie du procès-verbal est envoyée aux délégués des salariés et au délégué provincial chargé du travail (article 66). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | L'employeur doit informer le salarié de la décision de licenciement en main propre contre reçu ou par lettre recommandée avec accusé de réception, dans un délai de 48 heures après la prise de décision. La justification du licenciement doit être apportée par l'employeur, et il doit prouver que le salarié a abandonné son poste. Le salarié a également le droit de se défendre et d'être entendu par l'employeur ou le représentant de celui-ci, dans un délai de huit jours à compter de la date de constatation de l'acte imputé. Une copie du procès-verbal est envoyée aux délégués des salariés et au délégué provincial chargé du travail. |
| Articles récupérés (top 5, score reranker) | 63 (0.961), 62 (0.901), 66 (0.797), 38 (0.765), 64 (0.702) |
| Articles de référence | 62, 63, 64, 65 |
| Articles pertinents | Oui |
| Exactitude juridique | Partielle |
| Qualité des citations | Partiellement incorrecte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 34.7 s (recherche 2.2 s, génération 25.6 s) |
| Verdict | **Échec** |
| Analyse | Notification sous 48 h et charge de la preuve (art. 63) : juste, mais « il doit prouver que le salarié a abandonné son poste » est sorti de son contexte. L'art. 66 (licenciement économique) est appliqué à tort. L'audition préalable (art. 62) a été retirée par G6. |

### Q31 (F) — Échec

| Élément | Résultat |
|---|---|
| Question | Combien de jours de congé annuel ai-je droit ? |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. — motif : `non_justifiee` |
| Réponse brute du modèle (avant G6) | Selon les dispositions du Code du travail marocain, vous avez droit à un congé annuel payé dont la durée est fixée comme suit : 1. Un jour et demi de travail effectif par mois de service. 2. Deux jours de travail effectifs par mois de service pour les salariés âgés de moins de dix-huit ans. Ces dispositions s'appliquent aux congés annuels payés selon les articles 231, 240, 232 et 235 du Livre II, Titre III, Chapitre IV, Section I du Code du travail. |
| Articles récupérés (top 5, score reranker) | 231 (0.976), 240 (0.945), 232 (0.945), 238 (0.923), 235 (0.895) |
| Articles de référence | 231, 232 |
| Articles pertinents | Oui |
| Exactitude juridique | Refus |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 27.4 s (recherche 2.0 s, génération 20.5 s) |
| Verdict | **Échec** |
| Analyse | Refus à tort : la réponse brute (1,5 jour par mois, art. 231) était juste. Implication faible car « Selon les dispositions du Code du travail marocain, vous avez droit » n'est pas neutralisé. |

### Q32 (F) — Échec

| Élément | Résultat |
|---|---|
| Question | Je travaille depuis 3 ans, combien de jours de vacances puis-je prendre ? |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. — motif : `chiffre_non_justifie` |
| Réponse brute du modèle (avant G6) | Selon le CONTEXTE, vous pouvez prétendre à un congé annuel payé après six mois de service continu dans la même entreprise ou chez le même employeur. Pour votre cas spécifique, cela signifie que vous avez travaillé pendant trois ans, soit environ 18 mois. (articles 231 et 232) En appliquant ces dispositions, votre congé annuel payé serait composé de: 1. Un jour et demi de travail effectif par mois de service: 18 x 1,5 = 27 jours de travail effectifs. 2. Deux jours de travail effectif par mois de service pour les salariés âgés de moins de dix-huit ans: 18 x 2 = 36 jours de travail effectifs. Ces deux éléments ajoutent donc votre congé annuel payé à: 27 + 36 = 63 jours de travail effectifs. Cette réponse est fournie à titre informatif à partir du Code du travail (version consolidée du 26 octobre 2011) et ne constitue pas un conseil juridique. |
| Articles récupérés (top 5, score reranker) | 231 (0.104), 232 (0.102), 240 (0.088), 238 (0.053), 239 (0.039) |
| Articles de référence | 231, 232 |
| Articles pertinents | Oui |
| Exactitude juridique | Refus |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 46.4 s (recherche 2.3 s, génération 35.9 s) |
| Verdict | **Échec** |
| Analyse | Refus. La réponse brute était fausse (« 3 ans = 18 mois », « 63 jours ») : G6 l'a bloquée à raison. |

### Q33 (F) — Échec

| Élément | Résultat |
|---|---|
| Question | Mon patron refuse mes vacances, que dit la loi ? |
| Réponse affichée | Ces violations peuvent entraîner une amende applicable autant de fois qu'il y a de salariés concernés, sans atteindre le montant maximal de 20.000 dirhams (article 268). _Une partie de la réponse générée a été retirée : elle n'était pas justifiée par le texte des articles fournis._ |
| Réponse brute du modèle (avant G6) | La loi prévoit que votre patron peut être pénalisé selon plusieurs articles du Code du travail. Selon [Article 278], il peut être puni d'une amende de 300 à 500 dirhams pour le refus d'accorder le congé annuel payé ou pour le non-respect des dispositions relatives à l'indemnité compensatrice. De plus, selon [Article 262], il est interdit à tout employeur d'occuper un salarié en congé annuel payé d'une autre entreprise alors qu'il savait que ce salarié était bénéficiaire d'un congé annuel payé. Ces violations peuvent entraîner une amende applicable autant de fois qu'il y a de salariés concernés, sans atteindre le montant maximal de 20.000 dirhams. |
| Articles récupérés (top 5, score reranker) | 278 (0.098), 268 (0.065), 262 (0.031), 224 (0.028), 251 (0.027) |
| Articles de référence | 245, 268 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Partielle |
| Qualité des citations | Correcte |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 41.8 s (recherche 2.1 s, génération 33.0 s) |
| Verdict | **Échec** |
| Analyse | Affiche seulement « Ces violations peuvent entraîner une amende… (art. 268) ». Manquent le montant (300 à 500 DH) et la fixation des dates par l'employeur (art. 245). |

### Q34 (F) — Échec

| Élément | Résultat |
|---|---|
| Question | Est-ce que les congés non pris peuvent être compensés financièrement ? |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. — motif : `non_justifiee` |
| Réponse brute du modèle (avant G6) | La loi n° 65-99 du 1er juillet 1999 précise que les congés non pris peuvent être compensés financièrement selon certaines conditions. Selon l'article 251 du code du travail, lorsque le salarié a eu au moins six mois de service continu dans la même entreprise ou chez le même employeur, il doit recevoir une indemnité compensatrice pour le congé annuel payé ou les fractions des congés dont il n'a pas bénéficié. Cela s'applique également si le salarié n'a pas pu bénéficier de la totalité du congé annuel payé ou des congés annuels afférents aux deux années précédentes. La loi n° 65-99 précise ainsi les conditions sous lesquelles ces indemnités peuvent être versées. (articles 251 et 261). |
| Articles récupérés (top 5, score reranker) | 251 (0.144), 261 (0.038), 252 (0.037), 255 (0.035), 258 (0.029) |
| Articles de référence | 251, 252, 242 |
| Articles pertinents | Oui |
| Exactitude juridique | Refus |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 39.8 s (recherche 2.1 s, génération 28.8 s) |
| Verdict | **Échec** |
| Analyse | Refus à tort : la réponse brute (indemnité compensatrice en cas de rupture, art. 251) était juste pour l'essentiel. Manque aussi : l'abandon contre indemnité est nul (art. 242). |

### Q35 (F) — Échec

| Élément | Résultat |
|---|---|
| Question | Explique-moi simplement les règles du congé annuel au Maroc. |
| Réponse affichée | *(refus)* Je ne trouve pas la réponse à cette question dans les articles du Code du travail marocain qui m'ont été fournis. — motif : `affirmation_contredite` |
| Réponse brute du modèle (avant G6) | Le congé annuel au Maroc est accordé pendant toute l'année selon les dispositions légales. Il peut être pris en deux formes principales : le congé annuel payé et l'indemnité compensatrice du congé annuel. Le congé annuel payé comprend une durée maximale de 30 jours de travail effectif, augmentée d'un jour et demi par période de cinq ans de service. La durée du congé annuel est déterminée par les articles 232 et 238 du Code du Travail. Les dispositions relatives au congé annuel sont régies par les articles 244 et 245 du même code. |
| Articles récupérés (top 5, score reranker) | 268 (0.182), 244 (0.122), 245 (0.041), 232 (0.036), 238 (0.029) |
| Articles de référence | 231, 232, 245, 240 |
| Articles pertinents | Partiellement |
| Exactitude juridique | Refus |
| Qualité des citations | — |
| Hallucination (réponse affichée) | Non |
| Temps de réponse | 32.6 s (recherche 2.0 s, génération 24.3 s) |
| Verdict | **Échec** |
| Analyse | Refus (contradiction). La réponse brute contenait des erreurs ; l'art. 231 n'était pas dans le contexte. |
