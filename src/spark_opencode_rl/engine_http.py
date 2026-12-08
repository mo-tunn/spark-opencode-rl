from __future__ import annotations

import hmac
import json
import secrets
import threading
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .inference_queue import DynamicBatchQueue
from .provider import ContextLimitExceeded, EngineReply, EpisodeSession, SparkChat


class PolicyEndpoint:
    """Authenticated OpenAI-compatible endpoint with isolated episode sessions."""

    def __init__(self, engine: SparkChat, key: str, *, max_batch_size: int = 1,
                 max_queue_size: int = 16, batch_wait_ms: float = 8.0):
        self.engine = engine
        self.key = key  # Retained as the root secret for artifact redaction.
        self._sessions: dict[str, EpisodeSession] = {}
        self._lock = threading.RLock()
        self._batch_sizes: list[int] = []
        self._batch_queue = DynamicBatchQueue(
            engine.complete_batch, max_batch_size=max_batch_size,
            max_queue_size=max_queue_size, wait_ms=batch_wait_ms,
        )

    def begin(self, *, seed: int, revision: str, token_budget: int, episode_id: str = "") -> EpisodeSession:
        if token_budget < 1 or not revision:
            raise ValueError("Episode policy identity and token budget are required")
        session = EpisodeSession(secrets.token_urlsafe(32), seed, revision, token_budget, [],
                                 lock=threading.Lock(), episode_id=episode_id)
        with self._lock:
            if session.key in self._sessions:
                raise RuntimeError("Duplicate episode credential")
            self._sessions[session.key] = session
        return session

    def end(self, session: EpisodeSession) -> None:
        with self._lock:
            self._sessions.pop(session.key, None)

    def _session(self, credential: str) -> EpisodeSession | None:
        with self._lock:
            for key, session in self._sessions.items():
                if hmac.compare_digest(credential, f"Bearer {key}"):
                    return session
        return None

    def _dispatch(self, request: dict, credential: str) -> dict:
        session = self._session(credential)
        if session is None:
            raise PermissionError("Unknown or expired episode credential")
        assert session.lock is not None
        with session.lock:
            if session.context_error is not None:
                raise session.context_error
            maximum = request.get("max_completion_tokens") or request.get("max_tokens")
            if maximum is None:
                maximum = self.engine.turn_limit
            if type(maximum) is not int or maximum < 1:
                raise ValueError("Invalid completion limit")
            available = session.token_budget
            if maximum > available:
                request = dict(request, max_completion_tokens=available)
                maximum = available
            if maximum < 1:
                raise ValueError("Episode token budget exhausted")
            call_index = session.next_call_index
            session.next_call_index += 1
            session.token_budget -= maximum

        try:
            result, queue_wait, _ = self._batch_queue.submit(
                (request, session.seed, call_index, session.revision), timeout=180,
            )
        except BaseException as error:
            with session.lock:
                session.failed_calls += 1
                session.token_budget += maximum
                if isinstance(error, ContextLimitExceeded) and session.context_error is None:
                    session.context_error = error
                    print(f"episode {session.episode_id or 'unlabeled'} context limit: "
                          f"call={call_index}, prompt_tokens={error.prompt_tokens}, "
                          f"limit={error.context_limit}", flush=True)
            raise
        result = replace(result, queue_wait_seconds=queue_wait + result.queue_wait_seconds)
        with session.lock:
            session.replies.append(result)
            session.token_budget += maximum - len(result.sample.output_ids)
        with self._lock:
            self._batch_sizes.append(result.batch_size)
        return result.response

    def close(self) -> None:
        self._batch_queue.close()

    @property
    def batch_metrics(self) -> dict:
        with self._lock:
            sizes = tuple(self._batch_sizes)
        return {"requests": len(sizes), "batch_sizes": list(sizes),
                "mean_batch_size": sum(sizes) / len(sizes) if sizes else 0.0,
                "max_batch_size": max(sizes, default=0)}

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

            def credential(self) -> str:
                return self.headers.get("Authorization", "")

            def do_GET(self) -> None:
                if endpoint._session(self.credential()) is None:
                    self.respond(401, {"error": {"message": "Episode authentication required"}})
                elif self.path == "/v1/models":
                    self.respond(200, {"object": "list", "data": [{"id": "spark", "object": "model"}]})
                else:
                    self.respond(404, {"error": {"message": "Unknown path"}})

            def do_POST(self) -> None:
                credential = self.credential()
                if endpoint._session(credential) is None:
                    self.respond(401, {"error": {"message": "Episode authentication required"}})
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
                    response = endpoint._dispatch(body, credential)
                except ContextLimitExceeded as error:
                    self.respond(400, {"error": {"message": str(error), "type": "invalid_request_error",
                                                 "code": "context_length_exceeded"}})
                    return
                except (KeyError, TypeError, ValueError) as error:
                    self.respond(400, {"error": {"message": str(error), "type": "invalid_request_error"}})
                    return
                except PermissionError as error:
                    self.respond(401, {"error": {"message": str(error)}})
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
                self.close()
