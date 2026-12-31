"""Tests de l'interface (rendu et conversation), sans LLM ni GPU : générateur et retriever factices.

    python -m unittest tests/test_app.py -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from app import CONV_MAX, DEFAULT_SETTINGS, App, mark_citations  # noqa: E402
from generate import DISCLAIMER, REFUSAL  # noqa: E402
from tests.test_generate import FakeRetriever, StubGenerator  # noqa: E402


def make_app(reply, arts=(14, 13, 502)):
    return App(generator_obj=StubGenerator(reply), retriever_obj=FakeRetriever(list(arts)))


class TestRender(unittest.TestCase):
    def test_cited_articles_as_source_cards(self):
        app = make_app("Trois mois pour les cadres, renouvelable une fois (article 14).")
        md, sources, meta = app.ask("période d'essai cadre ?")
        self.assertIn("Trois mois", md)
        self.assertEqual(md.count(DISCLAIMER), 1)                     # avertissement, une seule fois
        self.assertIn("Sources juridiques", sources)
        self.assertIn("<details class='src'>", sources)               # carte dépliable
        self.assertIn("Article 14", sources)
        self.assertIn("un mois et demi pour les employés", sources)   # texte intégral de l'art. 14
        self.assertIn("De la période d&#x27;essai", sources)          # intitulé de la subdivision
        self.assertIn("Chapitre premier", sources)                    # place dans le Code
        self.assertNotIn("Article 13", sources)                       # consulté mais non cité
        self.assertIn("<td>1</td><td>14</td>", meta)                  # détails techniques

    def test_citation_is_highlighted_not_invented(self):
        self.assertEqual(mark_citations("Trois mois (article 14)."),
                         "Trois mois <span class='cite'>article 14</span>.")
        self.assertEqual(mark_citations("Sans référence."), "Sans référence.")

    def test_refusal_shows_reason_and_no_card(self):
        app = make_app(REFUSAL)
        md, sources, meta = app.ask("TVA ?")
        self.assertIn("state-card info", md)                         # refus juridique, pas une panne
        self.assertIn("Informations insuffisantes", md)
        self.assertIn("Motif", md)
        self.assertIn(DISCLAIMER, md)
        self.assertEqual(sources, "")
        self.assertNotIn("Sources vérifiées", md + meta)

    def test_html_is_escaped(self):
        app = make_app("Trois mois <img src=x onerror=alert(1)> (article 14).")
        app.articles[14] = dict(app.articles[14], texte="<script>alert(1)</script>")
        md, sources, _ = app.ask("période d'essai")
        self.assertNotIn("<script>", sources)
        self.assertIn("&lt;script&gt;", sources)
        self.assertNotIn("<img", md)                                  # HTML du modèle neutralisé

    def test_abrogated_badge(self):
        app = make_app("Cet article a été abrogé (article 256).", arts=(256,))
        _, sources, _ = app.ask("article 256")
        self.assertIn("badge", sources)
        self.assertIn("abrogé", sources)

    def test_input_validation(self):
        app = make_app("Trois mois pour les cadres (article 14).")
        self.assertEqual(app.ask("  ")[0], "")                        # saisie vide : rien ne se passe
        self.assertIn("Recherche désactivée", app.ask("q", False, False, True)[0])
        self.assertIn("Question trop courte", app.ask("a ?")[0])


class PieceGenerator(StubGenerator):
    """Diffuse la réponse en morceaux, ou lève une erreur."""
    def __init__(self, reply, error=None):
        super().__init__(reply)
        self.error = error

    def stream(self, messages, **kw):
        self.calls += 1
        if self.error:
            raise self.error
        for i in range(0, len(self.reply), 12):
            yield self.reply[i:i + 12]


def stream_app(reply, arts=(14, 13, 502), error=None, score=0.9):
    return App(generator_obj=PieceGenerator(reply, error), retriever_obj=FakeRetriever(list(arts), score))


class TestConversation(unittest.TestCase):
    def run_chat(self, app, q="période d'essai cadre ?", store=None, cid=None, settings=None):
        return list(app.chat_stream(q, store or {"items": []}, cid, settings or dict(DEFAULT_SETTINGS)))

    def test_streaming_draft_then_verified_answer(self):
        steps = self.run_chat(stream_app("Trois mois pour les cadres, renouvelable une fois (article 14)."),
                              settings=dict(DEFAULT_SETTINGS, perf=True))
        contents = [s[0][-1]["content"] for s in steps]
        self.assertIn("typing", contents[0])                          # indicateur de chargement
        self.assertIn("Analyse de votre question", contents[0])
        drafts = [c for c in contents if "draft-label" in c]
        self.assertTrue(drafts)                                       # affichage progressif
        self.assertNotIn(DISCLAIMER, drafts[0])                       # un brouillon n'est pas une réponse
        msgs, store, cid = steps[-1]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        final = msgs[-1]["content"]
        self.assertIn("Sources vérifiées", final)
        self.assertIn("Article 14", final)
        self.assertIn("total", final)
        self.assertIn("recherche", final)
        self.assertIn("génération", final)
        self.assertIn("1 article(s) utilisé(s)", final)
        self.assertEqual(final.count(DISCLAIMER), 1)
        self.assertEqual(len(store["items"]), 1)                      # nouvelle conversation créée
        self.assertEqual(store["items"][0]["id"], cid)
        self.assertEqual(store["items"][0]["title"], "période d'essai cadre ?")
        self.assertEqual(store["items"][0]["turns"][0]["cited"], [14])

    def test_follow_up_goes_to_same_conversation(self):
        app = stream_app("Trois mois pour les cadres (article 14).")
        _, store, cid = self.run_chat(app)[-1]
        msgs, store2, cid2 = self.run_chat(app, "Et pour un ouvrier ?", store, cid)[-1]
        self.assertEqual(cid2, cid)
        self.assertEqual(len(store2["items"]), 1)
        self.assertEqual(len(store2["items"][0]["turns"]), 2)
        self.assertEqual(len(msgs), 4)
        self.assertEqual(len(store["items"][0]["turns"]), 1)          # l'état d'origine n'est pas modifié

    def test_unsourced_draft_is_replaced_by_refusal(self):
        steps = self.run_chat(stream_app("Trois mois pour les cadres, renouvelable une fois."))
        self.assertTrue(any("draft-label" in s[0][-1]["content"] for s in steps))
        final = steps[-1][0][-1]["content"]
        self.assertIn("Informations insuffisantes", final)
        self.assertNotIn("Trois mois", final)                         # le brouillon ne reste jamais
        self.assertNotIn("details class='src'", final)
        self.assertNotIn("Trois mois", str(steps[-1][1]))             # ni dans l'historique enregistré

    def test_api_errors_are_explained(self):
        class ConnectionError_(Exception):
            pass
        ConnectionError_.__name__ = "ConnectionError"
        for err, expected in [(RuntimeError("GROQ_API_KEY non défini"), "Service indisponible"),
                              (RuntimeError("Groq : échec après 6 tentatives (429)"), "saturé"),
                              (RuntimeError("Groq HTTP 401. Réponse : Invalid API Key"), "Service indisponible"),
                              (ConnectionError_("Max retries exceeded"), "Connexion impossible"),
                              (ValueError(r"C:\Users\x\secret.py ligne 3"), "Impossible de générer une réponse")]:
            msgs, store, _ = self.run_chat(stream_app("x", error=err))[-1]
            final = msgs[-1]["content"]
            self.assertIn("state-card error", final)                  # panne, distincte d'un refus
            self.assertIn(expected, final)
            self.assertIn("Réessayer", final)
            for leak in ("GROQ_API_KEY", ".env", "Invalid API Key", "secret.py", "Traceback", "429"):
                self.assertNotIn(leak, final)                         # aucun détail technique affiché
            self.assertNotIn(DISCLAIMER, final)                       # ce n'est pas une réponse juridique
            self.assertNotIn(".py", str(store))                       # ni enregistré dans le navigateur
            self.assertTrue(store["items"][0]["turns"][0]["error"])

    def test_settings_hide_sources_and_metrics(self):
        app = stream_app("Trois mois pour les cadres (article 14).")
        st = dict(DEFAULT_SETTINGS, sources=False, perf=False)
        final = self.run_chat(app, settings=st)[-1][0][-1]["content"]
        self.assertNotIn("Sources juridiques", final)
        self.assertNotIn("génération", final)
        self.assertIn("Trois mois", final)
        self.assertIn(DISCLAIMER, final)                              # l'avertissement reste toujours

    def test_interface_language(self):
        app = stream_app("Trois mois pour les cadres (article 14).")
        final = self.run_chat(app, settings=dict(DEFAULT_SETTINGS, lang="en"))[-1][0][-1]["content"]
        self.assertIn("Legal sources", final)
        self.assertIn("Sources verified", final)

    def test_validation(self):
        app = stream_app("Trois mois (article 14).")
        msgs, store, cid = self.run_chat(app, "   ")[-1]
        self.assertEqual(msgs, [])
        self.assertEqual(store["items"], [])
        st = dict(DEFAULT_SETTINGS, dense=False, bm25=False)
        msgs, *_ = self.run_chat(app, "q", settings=st)[-1]
        self.assertIn("au moins un", msgs[-1]["content"])

    def test_conversations_are_capped_and_user_text_escaped(self):
        app = stream_app("Trois mois pour les cadres (article 14).")
        store = {"items": [{"id": f"c{i}", "title": f"q{i}", "turns": [], "ts": 0} for i in range(CONV_MAX)]}
        msgs, new, _ = self.run_chat(app, "<b>a</b>", store)[-1]
        self.assertEqual(len(new["items"]), CONV_MAX)
        self.assertEqual(new["items"][0]["title"], "<b>a</b>")       # stocké brut, échappé à l'affichage
        self.assertNotIn("<b>", msgs[0]["content"])

    def test_rtl_follows_answer_language(self):
        ar = stream_app("مدة عطلة الأمومة أربعة عشر أسبوعا (المادة 152).", arts=(152, 154))
        self.assertIn("rtl", self.run_chat(ar, "ما هي مدة عطلة الأمومة؟")[-1][0][-1]["content"])
        fr = stream_app("Quatorze semaines (article 152).", arts=(152, 154))
        self.assertNotIn("class='rtl'", self.run_chat(fr, "ما هي مدة عطلة الأمومة؟")[-1][0][-1]["content"])

    def test_low_rerank_score_refuses_without_llm(self):
        app = stream_app("Le taux de TVA est de 15 % (article 201).", arts=(201,), score=0.001)
        final = self.run_chat(app, "Quel est le taux de la TVA ?")[-1][0][-1]["content"]
        self.assertIn("state-card info", final)
        self.assertIn("Question hors du périmètre", final)
        self.assertNotIn("15 %", final)
        self.assertEqual(app.rag.generator.calls, 0)                 # le LLM n'est pas appelé

    def test_low_score_refusal_lists_related_articles_as_leads(self):
        app = stream_app("inutilisé", arts=(358, 345, 350, 359), score=0.002)
        final = self.run_chat(app, "c'est quoi le premier salaire un jeune diplômé ?")[-1][0][-1]["content"]
        self.assertIn("Informations insuffisantes", final)           # le refus reste un refus
        self.assertIn("Articles proches à consulter", final)
        self.assertIn("ne répond directement", final)                # présentés comme pistes
        self.assertNotIn("Sources juridiques", final)
        self.assertNotIn("Sources vérifiées", final)
        for a in (358, 345, 350):                                     # les 3 premiers, dans l'ordre
            self.assertIn(f"Article {a}<", final)
        self.assertNotIn("Article 359<", final)
        self.assertEqual(app.rag.generator.calls, 0)
        hidden = self.run_chat(app, "autre question hors sujet ?", settings=dict(DEFAULT_SETTINGS, sources=False))
        self.assertNotIn("Articles proches", hidden[-1][0][-1]["content"])

    def test_model_refusal_has_no_related_articles(self):
        app = stream_app(REFUSAL, arts=(14,))
        self.assertNotIn("Articles proches", self.run_chat(app)[-1][0][-1]["content"])

    def test_low_score_not_applied_to_arabic(self):
        app = stream_app("مدة عطلة الأمومة أربعة عشر أسبوعا (المادة 152).", arts=(152,), score=0.002)
        self.assertIn("Sources vérifiées", self.run_chat(app, "ما هي مدة عطلة الأمومة؟")[-1][0][-1]["content"])

    def test_repeated_question_served_from_cache(self):
        app = stream_app("Trois mois pour les cadres (article 14).")
        _, store, cid = self.run_chat(app)[-1]
        final = self.run_chat(app, "période d'essai cadre ?", store, cid,
                              dict(DEFAULT_SETTINGS, perf=True))[-1][0][-1]["content"]
        self.assertEqual(app.rag.generator.calls, 1)
        self.assertIn("cache", final)

    def test_only_loadable_models_are_offered(self):
        app = stream_app("x")
        self.assertEqual(app.model_choices, ["stub"])                # générateur local : pas de bascule
        self.assertIs(app.use_generator("groq:openai/gpt-oss-20b"), app.rag.generator)
        self.assertEqual(app.rag.generator.name, "stub")


class TestRefonteUI(unittest.TestCase):
    """Refonte de l'interface : ordre de la réponse, actions, erreurs, réessai, rien de sensible."""

    def run_chat(self, app, q="période d'essai cadre ?", store=None, cid=None, settings=None):
        return list(app.chat_stream(q, store or {"items": []}, cid, settings or dict(DEFAULT_SETTINGS)))

    def test_answer_order_content_sources_disclaimer_actions(self):
        final = self.run_chat(stream_app("Trois mois pour les cadres (article 14)."))[-1][0][-1]["content"]
        i_body, i_src = final.index("answer-body"), final.index("Sources juridiques")
        i_disc, i_act = final.index(DISCLAIMER), final.index("class='actions'")
        self.assertLess(i_body, i_src)
        self.assertLess(i_src, i_disc)
        self.assertLess(i_disc, i_act)
        self.assertIn("act copy", final)                              # copier la réponse
        self.assertIn("act view-src", final)                          # consulter les sources
        self.assertIn("Sources (1)", final)
        self.assertNotIn("total", final)                              # mesures masquées par défaut
        self.assertNotIn("Détails techniques", final)

    def test_sources_hidden_removes_sources_action(self):
        st = dict(DEFAULT_SETTINGS, sources=False)
        final = self.run_chat(stream_app("Trois mois (article 14)."), settings=st)[-1][0][-1]["content"]
        self.assertIn("act copy", final)
        self.assertNotIn("view-src", final)

    def test_refusal_has_no_copy_action_and_error_has_retry(self):
        refus = self.run_chat(stream_app(REFUSAL, arts=(14,)))[-1][0][-1]["content"]
        self.assertNotIn("act copy", refus)
        self.assertNotIn("retry", refus)                              # un refus ne se « réessaie » pas
        err = self.run_chat(stream_app("x", error=RuntimeError("boom")))[-1][0][-1]["content"]
        self.assertIn("act retry", err)
        self.assertNotIn("boom", err)

    def test_retry_removes_failed_turn_and_replays_question(self):
        app = stream_app("x", error=RuntimeError("panne"))
        _, store, cid = self.run_chat(app, "Durée du préavis ?")[-1]
        new_store, q = App.retry_store(store, cid)
        self.assertEqual(q, "Durée du préavis ?")
        self.assertEqual(new_store["items"][0]["turns"], [])
        self.assertEqual(len(store["items"][0]["turns"]), 1)          # l'état d'origine n'est pas modifié
        ok = stream_app("Trois mois (article 14).")
        _, store2, cid2 = self.run_chat(ok)[-1]
        self.assertEqual(App.retry_store(store2, cid2)[1], "")        # dernier tour réussi : rien à rejouer

    def test_too_short_question_card_without_conversation(self):
        app = stream_app("Trois mois (article 14).")
        msgs, store, cid = self.run_chat(app, "a")[-1]
        self.assertIn("Question trop courte", msgs[-1]["content"])
        self.assertIn("state-card warn", msgs[-1]["content"])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])   # échange à part
        self.assertEqual(store["items"], [])
        self.assertIsNone(cid)
        self.assertEqual(app.rag.generator.calls, 0)

    def test_refusal_categories(self):
        app = make_app("x")
        base = {"refused": True, "answer": REFUSAL}
        for reason, title in [("hors_domaine", "Question hors du périmètre"),
                              ("hors_corpus", "Source non couverte"),
                              ("precision_requise", "Question à préciser"),
                              ("score_retrieval", "Informations insuffisantes"),
                              ("chiffre_non_justifie", "Informations insuffisantes")]:
            self.assertIn(title, app.refusal_html(dict(base, reason=reason)))

    def test_model_labels_are_readable(self):
        self.assertEqual(App.model_label("groq:openai/gpt-oss-120b"), "GPT-OSS 120B (Groq)")
        self.assertEqual(App.model_label("local:Qwen/Qwen2.5-1.5B-Instruct:4bit"), "Qwen 1.5B (local)")

    def test_page_exposes_no_server_path_or_secret(self):
        import json
        app = stream_app("x")
        cfg = json.dumps(app.build().config, ensure_ascii=False, default=str)
        for leak in (ROOT.as_posix(), str(ROOT), "GROQ_API_KEY", "gsk_", ".env"):
            self.assertNotIn(leak, cfg)
        self.assertNotIn("GPU de", cfg)                               # informations d'exploitation : journal


if __name__ == "__main__":
    unittest.main()


class TestValidationCourte(unittest.TestCase):
    def test_saisie_trop_courte_refusee_sans_appel(self):
        from app import App
        self.assertIsNotNone(App._validate("a", True, True, "fr"))
        self.assertIsNotNone(App._validate(" ? ", True, True, "fr"))
        self.assertIsNone(App._validate("article 53", True, True, "fr"))
        self.assertIsNone(App._validate("CDD", True, True, "fr"))

