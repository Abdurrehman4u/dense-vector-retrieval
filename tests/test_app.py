import json
import unittest
from unittest.mock import patch

from app.rag import DenseIndex, GROQ_URL, answer_with_groq
from fastapi.testclient import TestClient
from app.main import app


class FakeEncoder:
    def encode_query(self, query, **kwargs):
        return [1.0, 0.0]


class DenseTests(unittest.TestCase):
    def test_vector_search_finds_semantic_match(self):
        index = DenseIndex(FakeEncoder(), [
            {"page": 1, "text": "unrelated office badge details"},
            {"page": 2, "text": "risk treatment requirements"},
        ], [[0.0, 1.0], [1.0, 0.0]])
        self.assertEqual(index.search("how to treat risk")[0]["page"], 2)

    def test_groq_request_uses_chat_completions_api(self):
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b'{"choices":[{"message":{"content":"Grounded answer [p. 4]."}}]}'

        with patch("app.rag.urlopen", return_value=FakeResponse()) as send:
            answer = answer_with_groq("Question", [{"page": 4, "text": "Evidence"}], "test-key", "test-model")
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, GROQ_URL)
        self.assertEqual(json.loads(request.data)["model"], "test-model")
        self.assertEqual(answer, "Grounded answer [p. 4].")

    def test_fastapi_health_and_query_routes(self):
        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["approach"], "dense vectors")
            with patch("app.main.answer_with_groq", return_value="Supported answer [p. 4]."):
                response = client.post("/query", json={"query": "risk assessment"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("[p. 4]", response.json()["answer"])
            self.assertTrue(response.json()["sources"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
