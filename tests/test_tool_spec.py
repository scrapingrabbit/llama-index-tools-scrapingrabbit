"""Runs the tool spec through the real scrapingrabbit client against a local HTTP server that plays the API."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from scrapingrabbit import ENDPOINTS, ScrapingRabbit

from llama_index.tools.scrapingrabbit import ScrapingRabbitToolSpec

REQUESTS = []


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        REQUESTS.append({"path": url.path, "query": parse_qs(url.query), "key": self.headers.get("x-api-key")})
        if parse_qs(url.query).get("url") == ["nocaptions"]:
            status, body = 404, {"success": False, "code": "UPSTREAM_NOT_FOUND", "message": "This video has no captions"}
        else:
            status, body = 200, {"success": True, "data": {"path": url.path, "big": "x" * 500}}
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class ToolSpecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.client = ScrapingRabbit("sr_live_testkey", base_url=f"http://127.0.0.1:{cls.server.server_port}/v1", max_retries=0)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        REQUESTS.clear()

    def tools(self, **kwargs):
        return {tool.metadata.name: tool for tool in ScrapingRabbitToolSpec(client=self.client, **kwargs).to_tool_list()}

    def test_one_tool_per_endpoint_with_param_descriptions(self):
        tools = self.tools()
        self.assertEqual(len(tools), len(ENDPOINTS))
        schema = tools["scrapingrabbit_youtube_comment_extractor"].metadata.fn_schema.model_json_schema()
        self.assertEqual(schema["required"], ["url"])
        self.assertIn("next_page_token", schema["properties"])
        self.assertTrue(schema["properties"]["url"]["description"])

    def test_tool_call_sends_only_given_params_and_returns_json_text(self):
        output = self.tools()["scrapingrabbit_youtube_comment_extractor"].call(url="https://youtu.be/abc")
        self.assertEqual(REQUESTS[0]["path"], "/v1/youtube/comments")
        self.assertEqual(REQUESTS[0]["query"], {"url": ["https://youtu.be/abc"]})
        self.assertEqual(REQUESTS[0]["key"], "sr_live_testkey")
        self.assertEqual(json.loads(output.content)["path"], "/v1/youtube/comments")

    def test_refusal_is_returned_as_text(self):
        output = self.tools()["scrapingrabbit_youtube_transcript"].call(url="nocaptions")
        self.assertEqual(output.content, "UPSTREAM_NOT_FOUND: This video has no captions (failed calls are not charged)")

    def test_bad_arguments_come_back_as_text_and_unknown_ones_are_dropped(self):
        tool = self.tools()["scrapingrabbit_youtube_transcript"]
        missing = tool.call()
        self.assertTrue(missing.content.startswith("INVALID_ARGUMENTS:"), missing.content)
        self.assertIn("url", missing.content)
        self.assertEqual(REQUESTS, [])
        tool.call(url="https://youtu.be/abc", lang="en")
        self.assertEqual(REQUESTS[0]["query"], {"url": ["https://youtu.be/abc"]})

    def test_long_answers_are_cut(self):
        output = self.tools(max_chars=100)["scrapingrabbit_account_credits"].call()
        self.assertTrue(output.content.endswith("[cut at 100 characters]"))

    def test_include_limits_tools_and_rejects_unknown_names(self):
        self.assertEqual(list(self.tools(include=["youtube_transcript"])), ["scrapingrabbit_youtube_transcript"])
        with self.assertRaises(ValueError):
            self.tools(include=["no_such_endpoint"])


if __name__ == "__main__":
    unittest.main()
