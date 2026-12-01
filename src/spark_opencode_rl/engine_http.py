from __future__ import annotations

import hmac
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .provider import EngineReply, SparkChat


class PolicyEndpoint:
    """A loopback-only adapter behind the upstream OpenEnv capture process."""

    def __init__(self, engine: SparkChat, key: str):
        self.engine = engine
        self.key = key
        self.lock = threading.Lock()
        self.seed: int | None = None
        self.replies: list[EngineReply] = []
        self.token_budget = 0
        self.failed_calls = 0

    def begin(self, *, seed: int, revision: str, token_budget: int) -> None:
        with self.lock:
            self.seed = seed
            self.engine.revision = revision
            self.replies.clear()
            self.token_budget = token_budget
            self.failed_calls = 0

    def complete(self, request: dict) -> dict:
        with self.lock:
            if self.seed is None or not self.token_budget:
                raise ValueError("No active policy episode or generated-token budget exhausted")
            # A true episode budget limits generation before the call, including auxiliary calls.
            maximum = request.get("max_completion_tokens") or request.get("max_tokens")
            if maximum is None:
                maximum = self.engine.turn_limit
            if type(maximum) is not int or maximum < 1:
                raise ValueError("Invalid completion limit")
            request = dict(request, max_completion_tokens=min(maximum, self.token_budget))
            try:
                result = self.engine.complete(request, seed=self.seed, call_index=len(self.replies))
            except Exception:
                self.failed_calls += 1
                raise
            self.replies.append(result)
            self.token_budget -= len(result.sample.output_ids)
            return result.response

    @contextmanager
    def listen(self, port: int = 0):
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self, status: int, value: dict) -> None:
                encoded = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def authorized(self) -> bool:
                return hmac.compare_digest(
                    self.headers.get("Authorization", ""), f"Bearer {endpoint.key}"
                )

            def do_GET(self) -> None:
                if not self.authorized():
                    self.respond(401, {"error": {"message": "Broker authentication required"}})
                elif self.path == "/v1/models":
                    self.respond(200, {"object": "list", "data": [{"id": "spark", "object": "model"}]})
                else:
                    self.respond(404, {"error": {"message": "Unknown path"}})

            def do_POST(self) -> None:
                if not self.authorized():
                    self.respond(401, {"error": {"message": "Broker authentication required"}})
                    return
                if self.path != "/v1/chat/completions":
                    self.respond(404, {"error": {"message": "Unknown path"}})
                    return
                try:
                    size = int(self.headers["Content-Length"])
                    if not 0 < size <= 2_000_000:
                        raise ValueError("Unsupported request size")
                    body = json.loads(self.rfile.read(size))
                    if not isinstance(body, dict):
                        raise ValueError("Expected a JSON object")
                    response = endpoint.complete(body)
                except (KeyError, TypeError, ValueError) as error:
                    self.respond(400, {"error": {"message": str(error), "type": "invalid_request_error"}})
                    return
                except Exception as error:
                    print(f"policy engine error: {type(error).__name__}: {error}", flush=True)
                    self.respond(500, {"error": {"message": "Policy execution failed"}})
                    return
                self.respond(200, response)

        with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}/v1"
            finally:
                server.shutdown()
                worker.join()
