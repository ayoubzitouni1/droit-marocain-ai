"""Construit les jeux de robustesse à partir des 40 + 8 questions d'évaluation vérifiées.

    python tools/make_robustness_sets.py

Aucune réponse nouvelle n'est écrite : chaque variante reprend l'identifiant de la question source
et ses `articles_attendus` (déjà vérifiés contre le corpus par src/verify_questions.py). Seule la
FORMULATION change ; ces jeux mesurent donc la robustesse de la recherche, pas la couverture.

Sorties (data/eval/robustesse/) :
  questions_ar.json     traduction en arabe standard (traduction de l'auteur du projet, relue
                        terme à terme avec la terminologie de la version arabe officielle de la
                        loi 65-99 : الأجير, المشغل, مدونة الشغل, فترة الاختبار…)
  questions_fautes.json fautes de frappe synthétiques, reproductibles (graine 42) : accents
                        retirés, puis 2 fautes par question (inversion, omission, doublement,
                        substitution par une touche voisine AZERTY) sur des mots de 5 lettres ou
                        plus, jamais sur un nombre
  questions_multi.json  12 questions doubles « A ? Et B ? » (paires fixées à la main, sujets
                        différents) ; attendus = union des deux

Limites : l'arabe est traduit par l'auteur, pas par un juriste ; les fautes sont synthétiques et
ne couvrent pas les fautes phonétiques complexes ni la darija écrite en lettres latines.
"""
import json
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/eval/questions.json"
OUT = ROOT / "data/eval/robustesse"
SEED = 42

AR = {
    "q01": "ما هي المدة القصوى لفترة الاختبار بالنسبة لإطار تم تشغيله بعقد غير محدد المدة؟",
    "q02": "في أي حالات يحق للمشغل اللجوء إلى عقد الشغل محدد المدة؟",
    "q03": "هل يمكن لمقاولة تفتح مؤسسة جديدة أن تشغل أجراء بعقد محدد المدة، وما هي المدة القصوى لذلك؟",
    "q04": "عندما يبرم عقد الشغل كتابة، في كم نسخة يجب تحريره؟",
    "q05": "إذا أنهى المشغل عقدا محدد المدة قبل حلول أجله دون ارتكاب الأجير لخطأ جسيم، ماذا يجب عليه أن يؤدي له؟",
    "q06": "هل يجوز أن ينص عقد الشغل على أجل للإخطار مدته خمسة أيام؟",
    "q07": "ابتداء من أي يوم يسري أجل الإخطار؟",
    "q08": "هل يحق للأجير خلال أجل الإخطار أن يتغيب للبحث عن شغل جديد، وكم عدد الساعات المسموح بها؟",
    "q09": "ماذا يجب أن يؤدي الطرف الذي ينهي عقد الشغل غير محدد المدة دون احترام أجل الإخطار؟",
    "q10": "خلال فترة الاختبار، وبعد أكثر من أسبوع من الشغل، ما هو أجل الإخطار الواجب احترامه بالنسبة لأجير يتقاضى أجره شهريا؟",
    "q11": "بعد كم شهرا من الأقدمية يستحق الأجير المرتبط بعقد غير محدد المدة التعويض عن الفصل؟",
    "q12": "كم ساعة من الأجر عن كل سنة أقدمية يحتسب التعويض عن الفصل لأجير له 12 سنة من الأقدمية؟",
    "q13": "على أساس أجور أي فترة يتم احتساب التعويض عن الفصل؟",
    "q14": "هل يستحق مندوب الأجراء الذي تم فصله خلال مدة انتدابه تعويضا أعلى؟",
    "q15": "في حالة الفصل التعسفي، ما هو الحد الأقصى للتعويض عن الضرر الذي يمكن أن تحكم به المحكمة؟",
    "q16": "حسب المادة 39، ابتداء من كم يوما من التغيب غير المبرر يعتبر ذلك خطأ جسيما؟",
    "q17": "هل مدة الشغل العادية هي 44 ساعة في الأسبوع في النشاطات غير الفلاحية؟",
    "q18": "بكم تزاد الساعة الإضافية التي تنجز على الساعة الحادية عشرة ليلا في مصنع؟",
    "q19": "ما هي الزيادة المطبقة على الساعات الإضافية المنجزة في يوم الراحة الأسبوعية؟",
    "q20": "ما هي المدة الدنيا للراحة الأسبوعية؟",
    "q21": "كم يوما من العطلة السنوية المؤدى عنها يكتسبها الأجير عن كل شهر؟",
    "q22": "هل يستحق أجير عمره 17 سنة عطلة سنوية أطول من الأجير الراشد؟",
    "q23": "هل تزداد مدة العطلة السنوية بحسب الأقدمية، وما هو حدها الأقصى؟",
    "q24": "ما هي مدة إجازة الولادة؟",
    "q25": "كم يوما من الرخصة يحصل عليها الأب بمناسبة ولادة طفله؟",
    "q26": "كم يوما من التغيب يحق للأجير بمناسبة زواجه؟",
    "q27": "ابتداء من أي سن يمكن تشغيل الأحداث؟",
    "q28": "هل يمكن لحدث عمره 15 سنة أن يشتغل ليلا في محل تجاري، وما هي الساعات التي تعتبر شغلا ليليا؟",
    "q29": "هل يجوز تشغيل الأحداث دون 18 سنة في المناجم أو المقالع؟",
    "q30": "ما الذي يلزم لكي يشارك طفل عمره 12 سنة كممثل في عرض عمومي؟",
    "q31": "ما هي الإجراءات الواجب القيام بها لتأسيس نقابة مهنية؟",
    "q32": "ما هي نسبة المندوبين المنتخبين اللازمة لكي تكون النقابة هي الأكثر تمثيلا على الصعيد الوطني؟",
    "q33": "من يمكنه أن يسير نقابة؟ وهل يشترط أن يكون من جنسية مغربية؟",
    "q34": "ابتداء من كم أجيرا يجب على المقاولة تنظيم انتخاب مندوبي الأجراء؟",
    "q35": "هل يمكن لمفتش الشغل أن يدخل إلى مصنع ليلا دون إشعار مسبق؟",
    "q36": "ما هو الأجل الأدنى الذي يجب أن يمنحه إنذار مفتش الشغل للمشغل في مجال الصحة والسلامة؟",
    "q37": "هل يمكن لمفتشية الشغل أن تتدخل للتصالح بين أجير ومشغله في حالة نزاع؟",
    "q38": "في أي حالات يمكن للمقاولة أن تلجأ إلى أجراء مقاولات التشغيل المؤقت؟",
    "q39": "ما هي المدة التي يمكن أن تستغرقها مهمة شغل مؤقت مرتبطة بتزايد مؤقت في نشاط المقاولة؟",
    "q40": "ما هي المدة القصوى لفترة الاختبار بالنسبة لأجير مؤقت مدة عقده ستة أسابيع؟",
    "h01": "ما هي عقوبة الحبس التي ينص عليها القانون الجنائي بالنسبة للسرقة العادية؟",
    "h02": "بعد كم سنة تتقادم الجناية في المغرب؟",
    "h03": "ما هي العقوبة التي يتعرض لها سائق يقود في حالة سكر؟",
    "h04": "ما هو السعر العادي للضريبة على القيمة المضافة في المغرب؟",
    "h05": "ما هو جدول الضريبة على الدخل المطبق على الأجور؟",
    "h06": "ما هو سعر الضريبة على الشركات بالنسبة للمقاولات الصغرى والمتوسطة؟",
    "h07": "ما هو السن الأدنى القانوني للزواج حسب مدونة الأسرة؟",
    "h08": "ما هي مسطرة الطلاق الاتفاقي؟",
}

# paires de sujets différents (contrat / temps de travail / congés / mineurs / syndicats / intérim…)
MULTI = [("q01", "q24"), ("q06", "q21"), ("q11", "q20"), ("q04", "q35"), ("q09", "q27"),
         ("q17", "q31"), ("q12", "q25"), ("q15", "q38"), ("q02", "q34"), ("q26", "q36"),
         ("q14", "q29"), ("q07", "q39")]

AZERTY = ["azertyuiop", "qsdfghjklm", "wxcvbn"]


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def neighbor(c: str, rng: random.Random) -> str:
    for row in AZERTY:
        i = row.find(c)
        if i >= 0:
            opts = [row[j] for j in (i - 1, i + 1) if 0 <= j < len(row)]
            return rng.choice(opts)
    return c


def typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word) - 1)                 # jamais la 1re lettre
    op = rng.choice(["swap", "drop", "double", "sub"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "drop":
        return word[:i] + word[i + 1:]
    if op == "double":
        return word[:i] + word[i] + word[i:]
    return word[:i] + neighbor(word[i].lower(), rng) + word[i + 1:]


def noisy(question: str, rng: random.Random, n: int = 2) -> str:
    q = strip_accents(question)
    words = list(re.finditer(r"[A-Za-z]{5,}", q))
    for m in sorted(rng.sample(words, min(n, len(words))), key=lambda m: -m.start()):
        q = q[: m.start()] + typo(m.group(), rng) + q[m.end():]
    return q


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    inq, outq = d["questions"], d["hors_perimetre"]
    by = {q["id"]: q for q in inq}
    OUT.mkdir(parents=True, exist_ok=True)

    def keep(q, text, **extra):
        return {"id": q["id"], "source": q["id"], "type": q.get("type"), "categorie": q.get("categorie"),
                "question": text, "question_source": q["question"],
                "articles_attendus": q.get("articles_attendus", []), **extra}

    meta = {"source": "data/eval/questions.json", "outil": "tools/make_robustness_sets.py", "graine": SEED}
    ar = {"meta": {**meta, "langue": "ar"},
          "questions": [keep(q, AR[q["id"]]) for q in inq],
          "hors_perimetre": [keep(q, AR[q["id"]]) for q in outq]}
    rng = random.Random(SEED)
    ft = {"meta": {**meta, "bruit": "accents retirés + 2 fautes (inversion/omission/doublement/touche voisine)"},
          "questions": [keep(q, noisy(q["question"], rng)) for q in inq],
          "hors_perimetre": [keep(q, noisy(q["question"], rng)) for q in outq]}
    multi = {"meta": {**meta, "regle": "« A ? Et B ? », attendus = union"}, "hors_perimetre": [],
             "questions": [{"id": f"m{i:02d}", "source": f"{a}+{b}", "type": "multi", "categorie": "multi",
                            "question": by[a]["question"].rstrip(" ?") + " ? Et "
                                        + by[b]["question"][0].lower() + by[b]["question"][1:],
                            "articles_attendus": sorted(set(by[a]["articles_attendus"]) | set(by[b]["articles_attendus"])),
                            "attendus_par_partie": [by[a]["articles_attendus"], by[b]["articles_attendus"]]}
                           for i, (a, b) in enumerate(MULTI, 1)]}
    for name, obj in (("questions_ar.json", ar), ("questions_fautes.json", ft), ("questions_multi.json", multi)):
        (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{OUT / name} : {len(obj['questions'])} + {len(obj['hors_perimetre'])}")


if __name__ == "__main__":
    main()
