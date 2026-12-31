"""
Porte de qualité du parsing : à exécuter après src/parse_code.py.

Contrôles :
  1. nombre d'articles, doublons, ordre, trous dans la numérotation
     (un trou est « expliqué » seulement s'il est documenté dans EXPLAINED_GAPS)
  2. articles anormalement courts (< 50 caractères) ou longs (> 3000)
  3. rattachement de chaque article à un Livre et à un Titre ; un Titre absent est
     « expliqué » seulement si le Livre entier n'a aucun intitulé « Titre » dans le
     PDF (vérification indépendante par extraction brute, option --pdf)
  4. résidus de parsing : appels de note collés à un mot, intitulés restés dans le
     corps, numéros de page, placeholders d'alinéas abrogés
  5. contre-vérification indépendante : comptage naïf des lignes « Article N » dans
     le texte brut du PDF, comparé au nombre d'articles parsés
  6. classement des articles les plus suspects (score cumulatif)

Code de sortie 1 si trou inexpliqué, doublon, ou rattachement Livre/Titre inexpliqué.

Usage :
    python src/validate_parse.py [--articles data/processed/articles.json]
                                 [--pdf data/raw/code-du-travail-fr.pdf]
                                 [--report data/processed/validation_report.md]
                                 [--top 3]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SHORT, LONG = 50, 3000
# Trous de numérotation connus et justifiés par le texte officiel (vide à ce jour :
# le texte consolidé conserve la numérotation 1..589, articles abrogés compris).
EXPLAINED_GAPS: dict[int, str] = {}

RESIDUAL_CHECKS = {
    "appel_de_note_colle": re.compile(r"[a-zà-ÿ\)][0-9]{1,3}(?=[\s.,;:]|$)"),
    "intitule_dans_corps": re.compile(
        r"^(Livre|Titre|Chapitre|Section|Sous-section)\s+([IVXL]+|premier)\b.*:", re.M),
    "article_dans_corps": re.compile(r"^Article\s+(\d+|premier)\s*$", re.M),
    "numero_de_page": re.compile(r"^-\s*\d+\s*-$", re.M),
}


def raw_pdf_crosscheck(pdf_path: Path) -> dict:
    """Extraction naïve indépendante du parseur (texte brut, sans typographie)."""
    import pdfplumber

    art_lines, titres_par_livre, livre = 0, defaultdict(int), None
    started = False
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for line in (page.extract_text() or "").splitlines():
                s = line.strip()
                m = re.match(r"^Livre\s+(\S+?)\s*:?(\s|$)", s)
                if m and s[:1] == "L":
                    started, livre = True, m.group(1).rstrip(":")
                    titres_par_livre.setdefault(livre, 0)
                if not started:
                    continue
                if re.match(r"^Titre\s+\S+", s):
                    titres_par_livre[livre] += 1
                # « Article 25635 » : numéro + appel de note collé -> compte quand même
                if re.match(r"^Article\s+(premier|\d+)\s*$", s):
                    art_lines += 1
    return {"lignes_article": art_lines, "titres_par_livre": dict(titres_par_livre)}


def livre_key(raw: str) -> str:
    r = raw.lower()
    return {"préliminaire": "préliminaire", "premier": "premier"}.get(r, raw.upper().replace("L", "I"))


def suspicion(a: dict) -> tuple[int, list[str]]:
    score, why = 0, []
    n = a["nb_caracteres"]
    if n < SHORT:
        score += 5; why.append(f"très court ({n} car.)")
    if n > LONG:
        score += 3; why.append(f"très long ({n} car.)")
    if a["statut"] != "en_vigueur":
        score += 2; why.append(f"statut={a['statut']}")
    if a["titre"] is None:
        score += 1; why.append("sans titre")
    if a["page_fin"] - a["page_debut"] >= 2:
        score += 1; why.append(f"s'étend sur {a['page_fin'] - a['page_debut'] + 1} pages")
    if "[…]" in a["texte"]:
        score += 2; why.append("contient un alinéa supprimé […]")
    for name, rx in RESIDUAL_CHECKS.items():
        hits = rx.findall(a["texte"])
        if hits:
            score += 3; why.append(f"résidu:{name} x{len(hits)}")
    return score, why


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--articles", default="data/processed/articles.json", type=Path)
    ap.add_argument("--pdf", default="data/raw/code-du-travail-fr.pdf", type=Path)
    ap.add_argument("--report", default="data/processed/validation_report.md", type=Path)
    ap.add_argument("--top", default=3, type=int)
    ap.add_argument("--no-pdf-check", action="store_true")
    args = ap.parse_args(argv)

    data = json.loads(args.articles.read_text(encoding="utf-8"))
    arts = data["articles"]
    nums = [a["numero_article"] for a in arts]
    R: list[str] = []
    blocking: list[str] = []
    p = R.append

    p("# Rapport de validation du parsing\n")
    p(f"- Source : `{data['meta']['fichier']}` (sha256 `{data['meta']['sha256'][:16]}…`)")
    p(f"- Version du texte : {data['meta']['version_du_texte']}")
    p(f"- Notes de bas de page extraites : {data['meta']['nb_notes_bas_de_page']}")
    p(f"- Avertissements du parseur : {len(data['warnings'])}")
    for w in data["warnings"]:
        p(f"  - {w}")

    # 1. Numérotation -----------------------------------------------------------
    p("\n## 1. Numérotation\n")
    dup = [n for n, c in Counter(nums).items() if c > 1]
    disorder = [(a, b) for a, b in zip(nums, nums[1:]) if b <= a]
    full = set(range(1, max(nums) + 1))
    gaps = sorted(full - set(nums))
    unexplained = [g for g in gaps if g not in EXPLAINED_GAPS]
    p(f"- Articles extraits : **{len(arts)}** (de {min(nums)} à {max(nums)})")
    p(f"- Doublons : {dup or 'aucun'}")
    p(f"- Ruptures d'ordre : {disorder or 'aucune'}")
    p(f"- Trous : {gaps or 'aucun'}")
    for g in gaps:
        p(f"  - {g} : {EXPLAINED_GAPS.get(g, '**INEXPLIQUÉ**')}")
    if dup:
        blocking.append(f"doublons {dup}")
    if unexplained:
        blocking.append(f"trous inexpliqués {unexplained}")
    st = Counter(a["statut"] for a in arts)
    p(f"- Statuts : {dict(st)}")
    for a in arts:
        if a["statut"] != "en_vigueur":
            notes = "; ".join(n["texte"][:90] for n in a["notes"])
            p(f"  - Art. {a['numero_article']} ({a['statut']}) — note : {notes}")

    # 2. Longueurs ---------------------------------------------------------------
    p("\n## 2. Longueurs anormales\n")
    lens = sorted(a["nb_caracteres"] for a in arts)
    p(f"- Médiane : {lens[len(lens)//2]} car. ; min {lens[0]} ; max {lens[-1]}")
    short = [a for a in arts if a["nb_caracteres"] < SHORT]
    long_ = [a for a in arts if a["nb_caracteres"] > LONG]
    p(f"- < {SHORT} caractères : {len(short)}")
    for a in short:
        p(f"  - Art. {a['numero_article']} ({a['nb_caracteres']} car., {a['statut']}) : "
          f"{a['texte']!r}")
    p(f"- > {LONG} caractères : {len(long_)} "
      "(seront sous-découpés à l'étape 2 avec en-tête répété)")
    for a in long_:
        p(f"  - Art. {a['numero_article']} ({a['nb_caracteres']} car., "
          f"p.{a['page_debut']}-{a['page_fin']})")

    # 3. Hiérarchie ---------------------------------------------------------------
    p("\n## 3. Rattachement Livre / Titre\n")
    no_livre = [a["numero_article"] for a in arts if not a["livre"]]
    no_titre = [a for a in arts if not a["titre"]]
    p(f"- Sans livre : {no_livre or 'aucun'}")
    if no_livre:
        blocking.append(f"articles sans livre {no_livre}")
    raw = None
    if not args.no_pdf_check and args.pdf.exists():
        raw = raw_pdf_crosscheck(args.pdf)
    by_livre = defaultdict(list)
    for a in no_titre:
        by_livre[a["livre"]["numero"]].append(a["numero_article"])
    p(f"- Sans titre : {len(no_titre)} articles, répartis par livre :")
    for lv, ns in by_livre.items():
        livre_arts = [a for a in arts if a["livre"]["numero"] == lv]
        all_missing = len(ns) == len(livre_arts)
        n_raw = raw["titres_par_livre"].get(livre_key(lv), raw["titres_par_livre"].get(lv)) if raw else None
        explained = all_missing and n_raw == 0
        if explained:
            verdict = ("expliqué : ce Livre n'est pas subdivisé en Titres dans le texte officiel "
                       "(0 intitulé « Titre » trouvé dans le PDF brut)")
        elif raw is None and all_missing:
            verdict = "non vérifié (contre-vérification PDF désactivée par --no-pdf-check)"
        else:
            verdict = "**INEXPLIQUÉ**"
        p(f"  - Livre {lv} : {len(ns)}/{len(livre_arts)} articles (art. {ns[0]}–{ns[-1]}) — {verdict}")
        if not explained and not (raw is None and all_missing):
            blocking.append(f"Livre {lv}: titre manquant inexpliqué")
    p("  - Conséquence : pour ces Livres, le niveau `chapitre` est le premier niveau "
      "sous le Livre ; `titre` vaut `null` (fidèle à la source, pas d'invention).")

    # 4/5. Contre-vérification indépendante ------------------------------------
    p("\n## 4. Contre-vérification indépendante (texte brut du PDF)\n")
    if raw:
        ok = raw["lignes_article"] == len(arts)
        p(f"- Lignes « Article N » dans le texte brut : {raw['lignes_article']} "
          f"vs {len(arts)} parsés → {'OK' if ok else '**ÉCART**'}")
        p(f"- Intitulés « Titre » par Livre (brut) : {raw['titres_par_livre']}")
        if not ok:
            blocking.append("écart de comptage avec le texte brut")
    else:
        p("- (non exécutée)")

    p("\n## 5. Résidus de parsing\n")
    for name, rx in RESIDUAL_CHECKS.items():
        hits = [(a["numero_article"], m) for a in arts for m in rx.findall(a["texte"])]
        p(f"- {name} : {len(hits)}" + (f" → {hits[:10]}" if hits else ""))

    # 6. Les plus suspects -------------------------------------------------------
    p(f"\n## 6. Les {args.top} articles les plus suspects\n")
    ranked = sorted(arts, key=lambda a: (-suspicion(a)[0], a["numero_article"]))
    for a in ranked[: args.top]:
        sc, why = suspicion(a)
        h = " > ".join(
            f"{lv.capitalize()} {a[lv]['numero']}" for lv in
            ("livre", "titre", "chapitre", "section", "sous_section") if a[lv])
        p(f"### Article {a['numero_article']} — score {sc} : {', '.join(why)}\n")
        p(f"- Hiérarchie : {h}")
        p(f"- Pages : {a['page_debut']}–{a['page_fin']} ; statut : {a['statut']}")
        for n in a["notes"]:
            p(f"- Note {n['numero']} : {n['texte']}")
        txt = a["texte"] if len(a["texte"]) <= 700 else a["texte"][:350] + "\n[...]\n" + a["texte"][-300:]
        p("\n```text\n" + (txt or "(vide)") + "\n```\n")

    p("\n## Verdict\n")
    if blocking:
        p("**ÉCHEC — ne pas passer à l'étape 2** : " + " ; ".join(blocking))
    else:
        p("**OK** — numérotation continue, aucun rattachement inexpliqué. "
          "Étape 2 autorisée.")

    report = "\n".join(R)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(report)
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
