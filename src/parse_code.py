"""
Parse la version consolidée officielle du Code du travail marocain (loi n° 65-99,
PDF du portail Adala) en une entrée JSON par article, avec métadonnées hiérarchiques.

Principe : on s'appuie sur la typographie du PDF (Word 2016), pas sur des longueurs
de texte arbitraires. Relevé effectué sur le PDF source (pages 11-200) :

    Book Antiqua 14 pt        -> corps des articles
    Book Antiqua Bold 14-18   -> intitulés (Livre, Titre, Chapitre, Section, Article)
    Book Antiqua 9-10 pt      -> appels de note en exposant (ex. « Article 256³⁵ »)
    Times New Roman 12 pt     -> notes de bas de page
    « - N - »                 -> numéro de page (pied de page)

Cas gérés explicitement :
  * « Article premier » -> numero_article = 1
  * appels de note collés aux numéros (« Article 25635 » en extraction naïve) :
    les exposants sont retirés AVANT la lecture du texte, puis rattachés à leur ligne
  * pieds de page « - N - » et zone des notes de bas de page exclus du corps
  * notes de bas de page conservées comme métadonnées (numérotation globale continue,
    ce qui permet de distinguer une nouvelle note d'une ligne de continuation)
  * articles abrogés (note « Abrogé par... » et corps vide) et alinéas abrogés
    (placeholder « ……… » + note « Abrogé ») -> champ `statut`
  * articles sur plusieurs pages : le flux de lignes est continu entre pages
  * intitulés sur deux lignes (« Livre II: Des conditions de travail et de la » /
    « rémunération ») : lignes grasses consécutives fusionnées
  * coquilles d'OCR/saisie dans les numéros romains (« Chapitre Il », « Section Ill »)

Usage :
    python src/parse_code.py [--pdf data/raw/code-du-travail-fr.pdf]
                             [--out data/processed/articles.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

VERSION_DU_TEXTE = "Version consolidée en date du 26 octobre 2011"
SOURCE_URL = (
    "https://adala.justice.gov.ma/api/uploads/2024/04/30/"
    "code%20du%20travail-1714463246806.pdf"
)

# --- Seuils typographiques (relevés sur le PDF, cf. docstring) -------------------
SUPERSCRIPT_MAX_SIZE = 11.0          # en dessous : appel de note en exposant
FOOTNOTE_FONT = "Times New Roman"    # notes de bas de page
FOOTNOTE_SIZE = (11.5, 12.5)
LINE_TOLERANCE = 7.0                 # pt : rattachement d'un exposant à sa ligne
INDENT_THRESHOLD = 12.0              # pt : retrait de 1re ligne => nouveau paragraphe

# --- Expressions régulières -----------------------------------------------------
PAGE_NUMBER_RE = re.compile(r"^-\s*\d+\s*-$")
ARTICLE_RE = re.compile(r"^Article\s+(premier|\d+)\s*$", re.IGNORECASE)
ROMAN = r"(?:premier|première|[IVXLl1]+|\d+)"
HEADING_RES = {
    "livre": re.compile(rf"^Livre\s+({ROMAN}|préliminaire)\s*:?\s*(.*)$", re.I),
    "titre": re.compile(rf"^Titre\s+({ROMAN})\s*:?\s*(.*)$", re.I),
    "chapitre": re.compile(rf"^Chapitre\s+({ROMAN})\s*:?\s*(.*)$", re.I),
    "sous_section": re.compile(rf"^Sous-section\s+({ROMAN})\s*:?\s*(.*)$", re.I),
    "section": re.compile(rf"^Section\s+({ROMAN})\s*:?\s*(.*)$", re.I),
}
LEVELS = ["livre", "titre", "chapitre", "section", "sous_section"]
PLACEHOLDER_RE = re.compile(r"[\.…]{5,}")
FOOTNOTE_START_RE = re.compile(r"^(\d{1,3})\s*(?:-\s*)?(.*)$")


def normalize_numeral(raw: str) -> str:
    """'Il' -> 'II', 'Ill' -> 'III', 'PREMIER' -> 'premier', '1' -> 'I'."""
    r = raw.strip()
    low = r.lower()
    if low in ("premier", "première"):
        return "premier"
    if low == "préliminaire":
        return "préliminaire"
    if r.isdigit():
        return to_roman(int(r))          # « Section 1 » -> « I »
    # coquilles : l minuscule ou 1 à la place de I
    return r.replace("l", "I").replace("1", "I").upper()


def to_roman(n: int) -> str:
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def clean_spaces(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.replace(" ", " ").replace("’", "'")
    return re.sub(r"[ \t]+", " ", s).strip()


# --- Lignes typées ----------------------------------------------------------------
@dataclass
class Line:
    page: int
    text: str
    x0: float
    top: float
    bold: bool
    markers: list[int] = field(default_factory=list)  # appels de note sur la ligne


def _is_footnote_char(ch: dict) -> bool:
    return FOOTNOTE_FONT in ch["fontname"] and FOOTNOTE_SIZE[0] <= ch["size"] <= FOOTNOTE_SIZE[1]


def extract_page(page, page_no: int) -> tuple[list[Line], list[str]]:
    """Retourne (lignes du corps, lignes de notes de bas de page) pour une page."""
    sup_page = page.filter(
        lambda o: o.get("object_type") == "char" and o["size"] < SUPERSCRIPT_MAX_SIZE
    )
    body_page = page.filter(
        lambda o: o.get("object_type") != "char"
        or (o["size"] >= SUPERSCRIPT_MAX_SIZE and not _is_footnote_char(o))
    )
    foot_page = page.filter(
        lambda o: o.get("object_type") == "char" and _is_footnote_char(o)
    )

    body: list[Line] = []
    for tl in body_page.extract_text_lines(strip=True, return_chars=True):
        text = clean_spaces(tl["text"])
        if not text or PAGE_NUMBER_RE.match(text):
            continue
        chars = [c for c in tl["chars"] if c["text"].strip()]
        bold = bool(chars) and sum("Bold" in c["fontname"] for c in chars) > len(chars) / 2
        body.append(Line(page_no, text, tl["x0"], tl["top"], bold))

    # Appels de note : mots en exposant composés de chiffres, rattachés à la ligne
    # du corps la plus proche verticalement.
    for w in sup_page.extract_words(keep_blank_chars=False):
        if not w["text"].isdigit():
            continue
        best = min(body, key=lambda l: abs(l.top - w["top"]), default=None)
        if best is not None and abs(best.top - w["top"]) <= LINE_TOLERANCE:
            best.markers.append(int(w["text"]))

    foot = [clean_spaces(tl["text"]) for tl in foot_page.extract_text_lines(strip=True)]
    foot = [f for f in foot if f and not PAGE_NUMBER_RE.match(f)]
    return body, foot


def parse_footnotes(foot_lines_by_page: list[tuple[int, list[str]]]) -> dict[int, str]:
    """Les notes sont numérotées globalement 1..N : une ligne qui commence par le
    numéro attendu ouvre une nouvelle note, sinon c'est une continuation (y compris
    une ligne commençant par une date, ex. « 1425 (9 Février 2005) ... »)."""
    notes: dict[int, str] = {}
    expected, current = 1, None
    for _page, lines in foot_lines_by_page:
        for ln in lines:
            m = FOOTNOTE_START_RE.match(ln)
            if m and int(m.group(1)) == expected:
                current = expected
                notes[current] = m.group(2).strip()
                expected += 1
            elif current is not None:
                notes[current] = (notes[current] + " " + ln).strip()
    return notes


# --- Construction des articles ----------------------------------------------------
def heading_match(text: str):
    for level, rx in HEADING_RES.items():
        m = rx.match(text)
        if m:
            return level, normalize_numeral(m.group(1)), m.group(2).strip()
    return None


def build_body(lines: list[Line], left_margin: float) -> str:
    """Recompose les paragraphes. Un saut de paragraphe exige (retrait de 1re ligne
    OU début d'énumération) ET une ligne précédente close par une ponctuation forte :
    les lignes de continuation en retrait suspendu des énumérations restent jointes."""
    out = ""
    for i, ln in enumerate(lines):
        t = PLACEHOLDER_RE.sub("[…]", ln.text)
        prev_closed = i > 0 and re.search(r"[.;:!?»]$", lines[i - 1].text.strip())
        new_par = i == 0 or (prev_closed and (
            ln.x0 - left_margin > INDENT_THRESHOLD
            or re.match(r"^(\d+\.|\d+\)|-|–|•|[a-z]\))\s", t)
        ))
        if i == 0:
            out = t
        elif new_par:
            out += "\n" + t
        elif out.endswith("-"):
            out += t            # mot composé coupé en fin de ligne (« main-d'œuvre »)
        else:
            out += " " + t
    return out.strip()


def parse(pdf_path: Path) -> dict:
    with pdfplumber.open(pdf_path) as pdf:
        pages = [extract_page(p, i + 1) for i, p in enumerate(pdf.pages)]

    all_lines = [ln for body, _ in pages for ln in body]
    notes = parse_footnotes([(i + 1, foot) for i, (_, foot) in enumerate(pages)])

    # Le texte normatif commence au premier intitulé « Livre » en gras
    # (avant : page de garde, dahir de promulgation, préface).
    start = next(
        i for i, ln in enumerate(all_lines)
        if ln.bold and heading_match(ln.text) and heading_match(ln.text)[0] == "livre"
    )
    lines = all_lines[start:]
    body_x0 = sorted(ln.x0 for ln in lines if not ln.bold)
    left_margin = body_x0[len(body_x0) // 10]  # 10e percentile : marge gauche

    ctx: dict[str, dict | None] = {lv: None for lv in LEVELS}
    articles: list[dict] = []
    warnings: list[str] = []
    cur: dict | None = None
    cur_lines: list[Line] = []
    heading_notes: list[int] = []       # notes portées par un intitulé de structure
    last_heading_level: str | None = None   # pour fusionner un intitulé sur 2 lignes

    def close_article():
        nonlocal cur, cur_lines
        if cur is None:
            return
        cur["texte"] = build_body(cur_lines, left_margin)
        markers = cur.pop("_markers") + [m for ln in cur_lines for m in ln.markers]
        cur["notes"] = [{"numero": m, "texte": notes.get(m, "")} for m in sorted(set(markers))]
        cur["page_fin"] = cur_lines[-1].page if cur_lines else cur["page_debut"]
        articles.append(cur)
        cur, cur_lines = None, []

    last_num = 0
    for ln in lines:
        am = ARTICLE_RE.match(ln.text)
        if am and not ln.bold:
            # Deux intitulés (art. 156 et 458) ne sont pas en gras dans le PDF officiel.
            # On accepte une ligne non grasse « Article N » seule sur sa ligne
            # uniquement si N suit immédiatement le dernier article (évite les faux
            # positifs d'une ligne de corps qui se terminerait par « Article N »).
            n = 1 if am.group(1).lower() == "premier" else int(am.group(1))
            if n == last_num + 1:
                warnings.append(f"p.{ln.page}: intitulé non gras accepté (séquence) : {ln.text!r}")
            else:
                am = None
        hm = heading_match(ln.text) if ln.bold else None

        if am:
            close_article()
            last_heading_level = None
            num = 1 if am.group(1).lower() == "premier" else int(am.group(1))
            last_num = num
            cur = {
                "id": f"art-{num}",
                "numero_article": num,
                "intitule": "Article premier" if num == 1 else f"Article {num}",
                **{lv: (dict(ctx[lv]) if ctx[lv] else None) for lv in LEVELS},
                "version_du_texte": VERSION_DU_TEXTE,
                "page_debut": ln.page,
                "_markers": ln.markers + heading_notes,
            }
            heading_notes = []
            continue

        if hm:
            close_article()
            level, numero, intitule = hm
            ctx[level] = {"numero": numero, "intitule": intitule}
            for lower in LEVELS[LEVELS.index(level) + 1:]:
                ctx[lower] = None
            heading_notes.extend(ln.markers)
            last_heading_level = level
            continue

        if ln.bold and last_heading_level is not None and cur is None:
            # 2e ligne d'un intitulé de structure
            node = ctx[last_heading_level]
            node["intitule"] = clean_spaces(node["intitule"] + " " + ln.text)
            heading_notes.extend(ln.markers)
            continue

        if not ln.bold and ln.text[:1].isupper() and (heading_match(ln.text) or ARTICLE_RE.match(ln.text)):
            warnings.append(f"p.{ln.page}: ligne non grasse ressemblant à un intitulé : {ln.text!r}")

        if cur is None:
            warnings.append(f"p.{ln.page}: texte hors article ignoré : {ln.text[:80]!r}")
            continue
        last_heading_level = None
        cur_lines.append(ln)

    close_article()

    # Coquille de saisie du PDF : « l'article279 » (espace manquant). Normalisé car
    # cela casse la recherche lexicale (« article 279 »).
    for a in articles:
        a["texte"] = re.sub(r"\b(articles?)(\d)", r"\1 \2", a["texte"])

    # Récupération des appels de note composés en taille normale (non en exposant,
    # ex. « professionnels102 » art. 586) : toute note sans appel rattaché est
    # recherchée sous forme collée à un mot, retirée du texte et rattachée.
    assigned = {n["numero"] for a in articles for n in a["notes"]}
    for num in sorted(set(notes) - assigned):
        rx = re.compile(rf"(?<=[a-zà-ÿ\)]){num}(?=[\s.,;:]|$)")
        hits = [a for a in articles if rx.search(a["texte"])]
        if len(hits) == 1:
            a = hits[0]
            a["texte"] = rx.sub("", a["texte"], count=1)
            a["notes"].append({"numero": num, "texte": notes[num]})
            a["notes"].sort(key=lambda n: n["numero"])
            warnings.append(f"art. {a['numero_article']}: appel de note {num} non exposant récupéré")
        else:
            warnings.append(f"note {num} sans appel rattaché à un article "
                            f"(portée par un intitulé ou hors texte normatif)")

    # Statut : abrogé / partiellement abrogé, d'après les notes « Abrogé ... »
    for a in articles:
        abrog = [n for n in a["notes"] if n["texte"].lower().startswith("abrogé")]
        residual = re.sub(r"\[…\]|[\s;.,:]", "", a["texte"])
        if abrog and len(residual) < 20:
            a["statut"] = "abrogé"
        elif abrog:
            a["statut"] = "partiellement_abrogé"
        else:
            a["statut"] = "en_vigueur"
        a["nb_caracteres"] = len(a["texte"])

    sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    return {
        "meta": {
            "source": "Loi n° 65-99 formant Code du travail (Maroc)",
            "source_url": SOURCE_URL,
            "fichier": pdf_path.name,
            "sha256": sha,
            "version_du_texte": VERSION_DU_TEXTE,
            "nb_articles": len(articles),
            "nb_notes_bas_de_page": len(notes),
            "parser": "src/parse_code.py",
            "pdfplumber_version": pdfplumber.__version__,
        },
        "warnings": warnings,
        "articles": articles,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--pdf", default="data/raw/code-du-travail-fr.pdf", type=Path)
    ap.add_argument("--out", default="data/processed/articles.json", type=Path)
    args = ap.parse_args(argv)

    result = parse(args.pdf)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{result['meta']['nb_articles']} articles -> {args.out} "
          f"({len(result['warnings'])} avertissements)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
