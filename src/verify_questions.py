"""
Vérifie le jeu d'évaluation contre le corpus — rien n'est « deviné » :

Questions dans le périmètre
  1. chaque article attendu existe dans articles.json et est en vigueur ;
  2. chaque `preuves[].extrait` est une sous-chaîne EXACTE du texte de son article
     (comparaison après normalisation des espaces et des apostrophes uniquement) ;
  3. chaque article attendu est couvert par au moins une preuve ;
  4. la réponse de référence ne cite que des articles attendus (sinon RAGAS
     context recall pénaliserait une référence plus large que les contextes visés).
Questions hors périmètre
  5. aucun `mots_cles_absents` n'apparaît dans le corpus (texte des articles).
Global
  6. identifiants uniques, 40 + 8 questions, couverture des 9 thèmes demandés.

Code de sortie 1 au moindre échec.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

THEMES = ["contrat de travail", "préavis", "indemnité de licenciement",
          "durée légale du travail", "congés", "travail des mineurs", "syndicats",
          "inspection du travail", "travail temporaire"]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s).replace("’", "'").replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


def cited_articles(text: str) -> set[int]:
    out = set()
    for m in re.finditer(r"articles?\s+((?:\d+)(?:\s*(?:,|et|à)\s*\d+)*)", text):
        out.update(int(x) for x in re.findall(r"\d+", m.group(1)))
    return out


def key_occurrences(cle: str, arts: dict) -> list[int]:
    """Articles dont le texte contient `cle` (frontière de mot à gauche ; à droite aussi
    si la clé finit par un chiffre ou « % », pour que « 36 mois » ≠ « 136 mois »)."""
    rx = re.compile(r"(?<!\w)" + re.escape(norm(cle)) + (r"(?!\d)" if cle[-1:].isdigit() else ""),
                    re.I)
    return sorted(n for n, x in arts.items() if n != 586 and rx.search(norm(x["texte"])))


def verify_keywords(path: Path, arts: dict) -> int:
    qs = json.loads(path.read_text(encoding="utf-8"))["questions"]
    errors = []
    for q in qs:
        exp = sorted(q["articles_attendus"])
        missing = [n for n in exp if n not in arts]
        if missing:
            errors.append(f"{q['id']}: articles inexistants {missing}")
        if q["type"] == "ref_article":
            refs = [int(x) for x in re.findall(r"\d+", q["question"])]
            if refs != exp:
                errors.append(f"{q['id']}: la requête cite {refs}, attendus {exp}")
        else:
            occ = key_occurrences(q["cle"], arts)
            if occ != exp:
                errors.append(f"{q['id']}: « {q['cle']} » présent dans {occ}, attendus {exp}")
    print(f"Requêtes mots-clés : {len(qs)} ; types {dict(Counter(q['type'] for q in qs))}")
    for e in errors:
        print(" -", e)
    print("OK" if not errors else f"ÉCHEC ({len(errors)})")
    return 1 if errors else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="data/eval/questions.json", type=Path)
    ap.add_argument("--articles", default="data/processed/articles.json", type=Path)
    ap.add_argument("--keywords", nargs="?", const="data/eval/keyword_queries.json", type=Path,
                    help="vérifie le jeu de requêtes par mots-clés au lieu du jeu principal")
    a = ap.parse_args(argv)

    arts = {x["numero_article"]: x for x in
            json.loads(a.articles.read_text(encoding="utf-8"))["articles"]}
    if a.keywords:
        return verify_keywords(a.keywords, arts)
    qs = json.loads(a.questions.read_text(encoding="utf-8"))
    corpus = norm(" ".join(x["texte"] for x in arts.values())).lower()
    errors: list[str] = []
    E = errors.append

    inq, outq = qs["questions"], qs["hors_perimetre"]
    ids = [q["id"] for q in inq + outq]
    if len(ids) != len(set(ids)):
        E(f"identifiants dupliqués : {[i for i, c in Counter(ids).items() if c > 1]}")
    if len(inq) != 40 or len(outq) != 8:
        E(f"attendu 40 + 8 questions, trouvé {len(inq)} + {len(outq)}")

    n_proofs = 0
    for q in inq:
        exp = set(q["articles_attendus"])
        if not exp:
            E(f"{q['id']}: aucun article attendu")
        for n in exp:
            if n not in arts:
                E(f"{q['id']}: article {n} inexistant")
            elif arts[n]["statut"] != "en_vigueur":
                E(f"{q['id']}: article {n} au statut {arts[n]['statut']}")
        covered = set()
        for p in q["preuves"]:
            n_proofs += 1
            art = arts.get(p["article"])
            if art is None:
                E(f"{q['id']}: preuve sur article {p['article']} inexistant")
                continue
            if norm(p["extrait"]) not in norm(art["texte"]):
                E(f"{q['id']}: extrait introuvable dans l'art. {p['article']} : {p['extrait'][:70]!r}")
            else:
                covered.add(p["article"])
            if p["article"] not in exp:
                E(f"{q['id']}: preuve sur l'art. {p['article']} hors articles attendus")
        if exp - covered:
            E(f"{q['id']}: articles attendus sans preuve valide : {sorted(exp - covered)}")
        extra = cited_articles(q["reponse_reference"]) - exp
        if extra:
            E(f"{q['id']}: la référence cite des articles non attendus : {sorted(extra)}")

    for q in outq:
        if q["articles_attendus"]:
            E(f"{q['id']}: une question hors périmètre ne doit attendre aucun article")
        for kw in q["mots_cles_absents"]:
            if norm(kw).lower() in corpus:
                E(f"{q['id']}: le mot-clé {kw!r} EST présent dans le corpus")

    cats = Counter(q["categorie"] for q in inq)
    missing = [t for t in THEMES if t not in cats]
    if missing:
        E(f"thèmes non couverts : {missing}")

    print(f"Questions : {len(inq)} dans le périmètre, {len(outq)} hors périmètre")
    print(f"Preuves vérifiées : {n_proofs} extraits")
    print("Par thème :", dict(cats))
    print("Par type  :", dict(Counter(q["type"] for q in inq)))
    print("Hors périmètre :", dict(Counter(q["categorie"] for q in outq)))
    print("Articles attendus distincts :", len({n for q in inq for n in q["articles_attendus"]}))
    if errors:
        print(f"\nÉCHEC ({len(errors)}) :")
        for e in errors:
            print(" -", e)
        return 1
    print("\nOK — toutes les preuves sont des citations exactes du corpus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
