import json, threading, unittest, urllib.request, urllib.error
from http.server import ThreadingHTTPServer
from piranha_host.backend import SimulatorBackend
from piranha_host.server import make_handler

class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0),
                                        make_handler(SimulatorBackend(), api_key="testkey"))
        cls.port = cls.httpd.server_address[1]
        cls.t = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.t.start()
    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown(); cls.httpd.server_close()
    def call(self, path, body=None, key="testkey"):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    def test_health(self):
        code, obj = self.call("/health")
        self.assertEqual(code, 200); self.assertEqual(obj["status"], "ok")
    def test_models(self):
        code, obj = self.call("/v1/models")
        self.assertEqual(code, 200); self.assertEqual(obj["data"][0]["id"], "piranha-simulator")
    def test_chat(self):
        code, obj = self.call("/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8})
        self.assertEqual(code, 200)
        self.assertIn("content", obj["choices"][0]["message"])
        self.assertEqual(obj["usage"]["completion_tokens"], 8)
    def test_generate(self):
        code, obj = self.call("/generate", {"prompt": "hello", "max_tokens": 4})
        self.assertEqual(code, 200); self.assertEqual(len(obj["tokens"]), 4)
    def test_auth_rejected(self):
        code, _ = self.call("/generate", {"prompt": "x"}, key="wrong")
        self.assertEqual(code, 401)
    def test_bounds(self):
        code, _ = self.call("/generate", {"prompt": "x", "max_tokens": 99999})
        self.assertEqual(code, 400)
        code, _ = self.call("/v1/chat/completions", {"messages": []})
        self.assertEqual(code, 400)
    def test_404(self):
        code, _ = self.call("/nope")
        self.assertEqual(code, 404)

if __name__ == "__main__":
    unittest.main()
