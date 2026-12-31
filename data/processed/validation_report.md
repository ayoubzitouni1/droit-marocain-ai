# Rapport de validation du parsing

- Source : `code-du-travail-fr.pdf` (sha256 `91c67dd23c5a2d9a…`)
- Version du texte : Version consolidée en date du 26 octobre 2011
- Notes de bas de page extraites : 102
- Avertissements du parseur : 4
  - p.65: intitulé non gras accepté (séquence) : 'Article 156'
  - p.156: intitulé non gras accepté (séquence) : 'Article 458'
  - note 1 sans appel rattaché à un article (portée par un intitulé ou hors texte normatif)
  - art. 586: appel de note 102 non exposant récupéré

## 1. Numérotation

- Articles extraits : **589** (de 1 à 589)
- Doublons : aucun
- Ruptures d'ordre : aucune
- Trous : aucun
- Statuts : {'en_vigueur': 587, 'partiellement_abrogé': 1, 'abrogé': 1}
  - Art. 32 (partiellement_abrogé) — note : Abrogé par l'article unique de la loi n° 48-06 relative à la suppression du service milita
  - Art. 256 (abrogé) — note : Abrogé par l'article unique de la loi 48-06 portant suppression du service militaire.

## 2. Longueurs anormales

- Médiane : 389 car. ; min 0 ; max 5802
- < 50 caractères : 1
  - Art. 256 (0 car., abrogé) : ''
- > 3000 caractères : 1 (seront sous-découpés à l'étape 2 avec en-tête répété)
  - Art. 586 (5802 car., p.197-200)

## 3. Rattachement Livre / Titre

- Sans livre : aucun
- Sans titre : 115 articles, répartis par livre :
  - Livre IV : 55/55 articles (art. 475–529) — expliqué : ce Livre n'est pas subdivisé en Titres dans le texte officiel (0 intitulé « Titre » trouvé dans le PDF brut)
  - Livre V : 19/19 articles (art. 530–548) — expliqué : ce Livre n'est pas subdivisé en Titres dans le texte officiel (0 intitulé « Titre » trouvé dans le PDF brut)
  - Livre VI : 37/37 articles (art. 549–585) — expliqué : ce Livre n'est pas subdivisé en Titres dans le texte officiel (0 intitulé « Titre » trouvé dans le PDF brut)
  - Livre VII : 4/4 articles (art. 586–589) — expliqué : ce Livre n'est pas subdivisé en Titres dans le texte officiel (0 intitulé « Titre » trouvé dans le PDF brut)
  - Conséquence : pour ces Livres, le niveau `chapitre` est le premier niveau sous le Livre ; `titre` vaut `null` (fidèle à la source, pas d'invention).

## 4. Contre-vérification indépendante (texte brut du PDF)

- Lignes « Article N » dans le texte brut : 589 vs 589 parsés → OK
- Intitulés « Titre » par Livre (brut) : {'préliminaire': 3, 'premier': 4, 'II': 5, 'III': 4, 'IV': 0, 'V': 0, 'VI': 0, 'VII': 0}

## 5. Résidus de parsing

- appel_de_note_colle : 0
- intitule_dans_corps : 0
- article_dans_corps : 0
- numero_de_page : 0

## 6. Les 3 articles les plus suspects

### Article 256 — score 7 : très court (0 car.), statut=abrogé

- Hiérarchie : Livre II > Titre III > Chapitre IV > Section IV
- Pages : 94–94 ; statut : abrogé
- Note 35 : Abrogé par l'article unique de la loi 48-06 portant suppression du service militaire.

```text
(vide)
```

### Article 586 — score 5 : très long (5802 car.), sans titre, s'étend sur 4 pages

- Hiérarchie : Livre VII
- Pages : 197–200 ; statut : en_vigueur
- Note 100 : Comparer avec l'article 58 du Dahir n° 1-03-196 du 16 Ramadan 1424 (11Novembre 2003) portant promulgation de la loi n° 02-03 relative à l'entrée et au séjour des étrangers au Royaume du Maroc, à l'émigration et l'immigration irrégulières; Bulletin Officiel n° 5162 du 25 Ramadan 1425 (20 Novembre 2003), p. 1295.
- Note 101 : Voir articles du 5 au 10 dudit dahir n°1-03-196.
- Note 102 : Bulletin Officiel n° 2339 du 23 Aout 1957, p. 1110.

```text
Sont abrogées, à la date d'entrée en vigueur de la présente loi, toutes dispositions contraires ou relatives au même objet et notamment :
Bureaux de placement :
Le dahir du 24 moharrem 1340 (27 septembre 1921) relatif aux bureaux de placement des travailleurs ;
Le décret royal n° 319-66 du 8 joumada I 1387 (14 août 1967) instituant des commissions 
[...]
n matière de différends collectifs du travail ;
Age de la retraite :
Le dahir n° 1-81-314 du 11 rejeb 1402 (6 mai 1982) portant promulgation de la loi n° 7-80 fixant la limite d'âge pour l'occupation d'un emploi salarié et imposant l'obligation à l'employeur de recruter un personnel de remplacement.
```

### Article 32 — score 4 : statut=partiellement_abrogé, contient un alinéa supprimé […]

- Hiérarchie : Livre premier > Titre premier > Chapitre V > Section I
- Pages : 24–25 ; statut : partiellement_abrogé
- Note 11 : Abrogé par l'article unique de la loi n° 48-06 relative à la suppression du service militaire, promulguée par le dahir n° 1-06-233 du 28 Rabii I 1428 (17 Avril 2007); Bulletin Officiel n° 5522 du 15 Rabii II 1428 (3 Avril 2007), p. 581.

```text
Le contrat est provisoirement suspendu :
1. […] ;
2. pendant l'absence du salarié pour maladie ou accident dûment constaté par un médecin ;
3. pendant la période qui précède et suit l'accouchement dans les conditions prévues par les articles 154 et 156 ci-dessous ;
4. pendant la période d'incapacité temporaire du salarié résultant d'un accident du 
[...]
salarié prévues par les articles 274, 275 et 277 ci-dessous ;
6. pendant la durée de la grève ;
7. pendant la fermeture provisoire de l'entreprise intervenue légalement.
Toutefois, nonobstant les dispositions prévues ci-dessus, le contrat de travail à durée déterminée prend fin à sa date d'échéance.
```


## Verdict

**OK** — numérotation continue, aucun rattachement inexpliqué. Étape 2 autorisée.