import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from app import app
from catalog import MedicineCatalog
from health_sources import _parse_results, search_health_topics
from workflow import (
    build_chat_chain,
    build_health_search_chain,
    build_workflow,
    valid_chat_response,
    valid_health_search,
)


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog = MedicineCatalog()

    def test_arabic_and_english_resolution(self):
        for query in ("سِيتال ٥٠٠مجم", "CETAL 500MG", "سيتال ۵۰۰ مجم"):
            with self.subTest(query=query):
                self.assertEqual([product.id for product in self.catalog.find(query)], ["cetal-500"])
        self.assertEqual(len(self.catalog.find("سيتال")), 4)
        self.assertEqual(self.catalog.find("unknown"), [])
        self.assertEqual(len(self.catalog.find("acetaminophen")), 15)

    def test_strict_matching_and_source_metadata(self):
        result = self.catalog.retrieve("cetal-500")
        self.assertEqual([product.id for product in result["matches"]], ["abimol-500", "paragesic-500"])
        excluded = {product.id: reasons for product, reasons in result["excluded"]}
        self.assertEqual(excluded["cetal-1000"], ["التركيز"])
        self.assertIn("المواد الفعّالة", excluded["abimol-extra"])
        self.assertIn("طريقة الاستخدام", excluded["paragesic-rectal-500"])
        self.assertEqual([doc.metadata["page"] for doc in result["documents"]], [40, 40, 41])

    def test_no_match_and_liquid_variant(self):
        self.assertEqual(self.catalog.retrieve("brufen-400")["matches"], [])
        liquid = self.catalog.retrieve("cetal-oral-250")["matches"]
        self.assertEqual([product.id for product in liquid], ["arkadolow-oral-250"])

    def test_graph_passes_evidence_and_uses_only_valid_generated_points(self):
        def answer(prompt):
            self.assertIn("Cetal 500 mg", prompt.to_string())
            self.assertIn("[EDA p. 40]", prompt.to_string())
            self.assertNotIn("Cetal 1000 mg", prompt.to_string())
            return '{"points":["strength","source","form"]}'

        graph = build_workflow(self.catalog, lambda: RunnableLambda(answer))
        result = graph.invoke({"product_id": "cetal-500", "focus": "strength"})
        self.assertEqual(result["explanation_mode"], "ai")
        self.assertEqual([key for key, _ in result["explanation"]], ["strength", "source", "form"])
        self.assertIn("500 mg", result["explanation"][0][1])

    def test_missing_or_invalid_model_uses_catalog(self):
        malicious = RunnableLambda(lambda _: '{"points":["source","take double dose"]}')
        for factory in (lambda: None, lambda: malicious):
            with self.subTest(factory=factory):
                result = build_workflow(self.catalog, factory).invoke(
                    {"product_id": "cetal-500", "focus": "source"}
                )
                self.assertEqual(result["explanation_mode"], "catalog")
                self.assertEqual([key for key, _ in result["explanation"]], ["source", "match"])

    def test_chat_chain_formats_context_and_parses_json(self):
        def answer(prompt):
            self.assertIn("بيانات كتالوج MedMatch", prompt.to_string())
            self.assertIn("صفحات MedlinePlus الرسمية", prompt.to_string())
            return '{"answer":"هذه معلومات عامة من المصدر.","sources":[0]}'

        chain = build_chat_chain(lambda: RunnableLambda(answer))
        result = chain.invoke({
            "health_context": "[0] Asthma",
            "catalog_context": "Cetal 500 mg",
            "history": [],
            "question": "إيه معلومات عامة عن الربو؟",
        })
        self.assertEqual(result["sources"], [0])

    def test_health_search_chain_and_response_validation(self):
        chain = build_health_search_chain(lambda: RunnableLambda(
            lambda prompt: '{"term":"asthma general information"}'
        ))
        result = chain.invoke({"question": "معلومات عامة عن الربو"})
        self.assertEqual(result["term"], "asthma general information")
        self.assertTrue(valid_health_search(result))
        self.assertFalse(valid_health_search({"term": "asthma OR filetype:pdf"}))
        self.assertTrue(valid_chat_response({"answer": "معلومة", "sources": [0]}, 1))
        self.assertFalse(valid_chat_response({"answer": "معلومة", "sources": [1]}, 1))

    def test_medlineplus_xml_parser_only_returns_official_pages(self):
        xml = b"""<nlmSearchResult><list>
          <document url="https://medlineplus.gov/asthma.html">
            <content name="healthTopic">
              <health-topic title="Asthma" url="https://medlineplus.gov/asthma.html">
                <full-summary>&lt;h3&gt;What is asthma?&lt;/h3&gt;&lt;p&gt;Avoid &lt;b&gt;triggers&lt;/b&gt;.&lt;/p&gt;</full-summary>
              </health-topic>
            </content>
          </document>
          <document url="https://example.com/fake">
            <content name="title">Fake</content>
            <content name="FullSummary">Not a trusted source</content>
          </document>
        </list></nlmSearchResult>"""
        results = _parse_results(xml)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Asthma")
        self.assertIn("Avoid triggers.", results[0]["summary"])


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_search_disambiguates_and_product_renders(self):
        result = self.client.get("/", query_string={"q": "سيتال"})
        self.assertIn("اختار السجل", result.get_data(as_text=True))
        result = self.client.get("/", query_string={"q": "سيتال ٥٠٠ مجم"})
        self.assertIn("أبيمول ٥٠٠ مجم", result.get_data(as_text=True))
        self.assertIn("#page=40", result.get_data(as_text=True))
        self.assertEqual(self.client.get("/catalog").status_code, 200)

    def test_unknown_and_invalid_model_input(self):
        result = self.client.get("/", query_string={"q": "<script>alert(1)</script>"})
        self.assertIn("الاسم مش موجود", result.get_data(as_text=True))
        self.assertNotIn("<script>alert(1)</script>", result.get_data(as_text=True))
        self.assertEqual(self.client.post("/explain", data={"p": "cetal-500", "focus": "dose"}).status_code, 400)
        self.assertEqual(self.client.get("/?p=not-in-catalog").status_code, 404)

    def test_chat_page_and_request_validation(self):
        self.assertEqual(self.client.get("/chat").status_code, 200)
        self.assertEqual(self.client.post("/api/chat", data="text/plain").status_code, 400)
        self.assertEqual(self.client.post("/api/chat", json={"message": ""}).status_code, 400)
        self.assertEqual(
            self.client.post("/api/chat", json={"message": "سؤال", "history": [{}]}).status_code,
            400,
        )

    def test_chat_requires_model_and_short_circuits_urgent_or_medication_requests(self):
        with patch("app.build_chat_chain", return_value=None), patch(
            "app.build_health_search_chain", return_value=None
        ):
            unavailable = self.client.post("/api/chat", json={"message": "عندي برد"})
        self.assertEqual(unavailable.status_code, 503)
        self.assertIn("Gemini", unavailable.json["error"])

        with patch("app.build_chat_chain", side_effect=AssertionError("model must not be called")):
            urgent = self.client.post("/api/chat", json={"message": "عندي صعوبة في التنفس"})
        self.assertEqual(urgent.status_code, 200)
        self.assertIn("الطوارئ", urgent.json["answer"])

    def test_chat_retrieves_sources_and_answers_general_health_questions(self):
        def answer(payload):
            self.assertIn("Asthma overview", payload["health_context"])
            self.assertIn("Cetal 500 mg", payload["catalog_context"])
            self.assertEqual(payload["history"], [("user", "السؤال السابق؟")])
            return {"answer": "هذه معلومات عامة عن الربو.", "sources": [0]}

        with (
            patch("app.build_chat_chain", return_value=RunnableLambda(answer)),
            patch("app.build_health_search_chain", return_value=RunnableLambda(
                lambda payload: {"term": "asthma"}
            )),
            patch("app.search_health_topics", return_value=[{
                "title": "Asthma overview",
                "url": "https://medlineplus.gov/asthma.html",
                "summary": "General information about asthma.",
            }]) as search,
        ):
            response = self.client.post("/api/chat", json={
                "message": "معلومات عامة عن الربو",
                "history": [{"role": "user", "content": "السؤال السابق؟"}],
            })
        self.assertEqual(response.status_code, 200)
        search.assert_called_once_with("asthma")
        self.assertEqual(response.json["sources"][0]["url"], "https://medlineplus.gov/asthma.html")

    def test_chat_does_not_invent_answer_when_no_trusted_source_is_found(self):
        with (
            patch("app.build_chat_chain", return_value=RunnableLambda(
                lambda _: self.fail("model should not be called without source results")
            )),
            patch("app.build_health_search_chain", return_value=RunnableLambda(
                lambda _: {"term": "rare condition"}
            )),
            patch("app.search_health_topics", return_value=[]),
        ):
            response = self.client.post("/api/chat", json={"message": "مرض نادر"})
        self.assertEqual(response.status_code, 404)
        self.assertIn("موثوقة", response.json["error"])

        with patch("app.build_chat_chain", return_value=RunnableLambda(
            lambda _: {"answer": "رد", "sources": [99]}
        )), patch("app.build_health_search_chain", return_value=RunnableLambda(
            lambda _: {"term": "asthma"}
        )), patch("app.search_health_topics", return_value=[{
            "title": "Asthma",
            "url": "https://medlineplus.gov/asthma.html",
            "summary": "Trusted summary",
        }]):
            invalid = self.client.post("/api/chat", json={"message": "سؤال"})
        self.assertEqual(invalid.status_code, 502)


if __name__ == "__main__":
    unittest.main()
