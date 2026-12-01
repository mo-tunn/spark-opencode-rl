"""Verify Modal's restricted sandbox networking before allocating a GPU."""

from __future__ import annotations

import hmac
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import modal

app = modal.App("spark-opencode-rl-sandbox-probe")


@app.function(timeout=150, cpu=(1, 1), memory=(1024, 1024), retries=0, max_containers=1,
              scaledown_window=2)
def probe_workspace(workspace_image: str) -> dict:
    key = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            ok = hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + key)
            answer = b"verified" if ok else b""
            self.send_response(200 if ok else 401)
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

    with ThreadingHTTPServer(("0.0.0.0", 18740), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with modal.forward(18740) as tunnel:
                assert urlsplit(tunnel.url).scheme == "https"
                sb = modal.Sandbox.create(
                    "sleep", "infinity", image=modal.Image.from_id(workspace_image),
                    timeout=80, idle_timeout=45, cpu=(1, 1), memory=(1536, 1536),
                    outbound_cidr_allowlist=[], outbound_domain_allowlist=[urlsplit(tunnel.url).hostname],
                    app=modal.App.lookup("spark-opencode-rl-network-probe-sandbox", create_if_missing=True),
                )
                try:
                    process = sb.exec(
                        "/bin/bash", "-ec",
                        "test \"$(opencode --version)\" = 1.19.6; "
                        "test ! -e /tests && test ! -e /solution && test ! -e /spark-model; "
                        "test -z \"${MODAL_TOKEN_ID:-}\" && test -z \"${MODAL_TOKEN_SECRET:-}\"; "
                        "test \"$(curl -sS --connect-timeout 3 --max-time 8 -o /dev/null -w '%{http_code}' \"$1\")\" = 401; "
                        "test \"$(curl -fsS --connect-timeout 3 --max-time 8 -H \"Authorization: Bearer $2\" \"$1\")\" = verified; "
                        "if curl -fsS --connect-timeout 2 --max-time 5 https://example.com >/dev/null 2>&1; then exit 12; fi; "
                        "echo restrictions-verified",
                        "probe", tunnel.url, key, timeout=30,
                    )
                    stdout, stderr = process.stdout.read().strip(), process.stderr.read().strip()
                    code = process.wait()
                    if code != 0 or stdout != "restrictions-verified":
                        raise ValueError(f"Sandbox network probe failed: exit={code}, detail={stderr}")
                    return {"sandbox_id": sb.object_id, "allowlisted_tls": True,
                            "unregistered_request_denied": True, "unrelated_egress_denied": True,
                            "pinned_opencode": "1.19.6"}
                finally:
                    sb.terminate()
        finally:
            server.shutdown()
            worker.join()


@app.local_entrypoint()
def preflight(workspace_image: str):
    print(json.dumps(probe_workspace.remote(workspace_image), sort_keys=True))
