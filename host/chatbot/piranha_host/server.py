"""Programmatic HTTP server for Piranha chatbot (stdlib only).

Endpoints:
  GET  /health                 -> {"status":"ok","backend":...}
  GET  /v1/models              -> OpenAI-style model list
  POST /v1/chat/completions    -> OpenAI-style chat completion
  POST /v1/completions         -> OpenAI-style text completion
  POST /generate               -> simple {"prompt":...,"max_tokens":n}

Binds 127.0.0.1 by default. Set PIRANHA_API_KEY to require
Authorization: Bearer <key>. Simulator backend output is tiny
synthetic-model gibberish until hardware backend is proven.
"""
from __future__ import annotations
import json, os, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_TOKENS = 512
MAX_BODY = 1_000_000
MODEL_ID = "piranha-simulator"

def _tokenize(text):
    return [t % 64 for t in text.encode("utf-8")[:64]] or [1]

def _detokenize(tokens):
    return bytes(t % 256 for t in tokens).decode("utf-8", "replace")

def make_handler(backend, api_key=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a):  # quiet
            pass
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def _authed(self):
            if not api_key:
                return True
            return self.headers.get("Authorization", "") == f"Bearer {api_key}"
        def do_GET(self):
            if self.path in ("/health", "/"):
                self._send(200, {"status": "ok", "backend": backend.name,
                                 "model": MODEL_ID,
                                 "hardware": backend.status().get("hardware", False)})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [
                    {"id": MODEL_ID, "object": "model", "owned_by": "lenaos-team"}]})
            else:
                self._send(404, {"error": {"message": "not found", "type": "invalid_request"}})
        def do_POST(self):
            if not self._authed():
                self._send(401, {"error": {"message": "unauthorized", "type": "auth"}})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY:
                self._send(400, {"error": {"message": "bad body size", "type": "invalid_request"}})
                return
            try:
                req = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeDecodeError):
                self._send(400, {"error": {"message": "invalid JSON", "type": "invalid_request"}})
                return
            n = req.get("max_tokens", 16)
            if not isinstance(n, int) or n < 1 or n > MAX_TOKENS:
                self._send(400, {"error": {"message": f"max_tokens 1..{MAX_TOKENS}",
                                           "type": "invalid_request"}})
                return
            if self.path == "/v1/chat/completions":
                msgs = req.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    self._send(400, {"error": {"message": "messages required",
                                               "type": "invalid_request"}})
                    return
                prompt = "\n".join(str(m.get("content", "")) for m in msgs
                                   if isinstance(m, dict))
            elif self.path in ("/v1/completions", "/generate"):
                prompt = req.get("prompt", "")
                if not isinstance(prompt, str) or not prompt:
                    self._send(400, {"error": {"message": "prompt required",
                                               "type": "invalid_request"}})
                    return
            else:
                self._send(404, {"error": {"message": "not found", "type": "invalid_request"}})
                return
            try:
                toks = backend.generate(_tokenize(prompt), n=n)
            except Exception as e:  # backend stub etc: honest 501
                self._send(501, {"error": {"message": str(e), "type": "backend"}})
                return
            text = _detokenize(toks)
            now = int(time.time())
            if self.path == "/generate":
                self._send(200, {"text": text, "tokens": toks, "model": MODEL_ID,
                                 "backend": backend.name})
            elif self.path == "/v1/chat/completions":
                self._send(200, {"id": f"chatcmpl-{now}", "object": "chat.completion",
                                 "created": now, "model": MODEL_ID,
                                 "choices": [{"index": 0, "finish_reason": "length",
                                              "message": {"role": "assistant",
                                                          "content": text}}],
                                 "usage": {"prompt_tokens": len(_tokenize(prompt)),
                                           "completion_tokens": len(toks)}})
            else:
                self._send(200, {"id": f"cmpl-{now}", "object": "text_completion",
                                 "created": now, "model": MODEL_ID,
                                 "choices": [{"index": 0, "finish_reason": "length",
                                              "text": text}],
                                 "usage": {"prompt_tokens": len(_tokenize(prompt)),
                                           "completion_tokens": len(toks)}})
    return Handler

def serve(backend, host="127.0.0.1", port=8765, api_key=None):
    if api_key is None:
        api_key = os.environ.get("PIRANHA_API_KEY") or None
    httpd = ThreadingHTTPServer((host, port), make_handler(backend, api_key))
    print(f"Piranha server http://{host}:{port} backend={backend.name} "
          f"auth={'on' if api_key else 'off (localhost only recommended)'}")
    print("POST /v1/chat/completions  POST /generate  GET /health")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0
