"""Use an existing Kaggle Jupyter session from a trusted local controller."""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests
import websocket


class KaggleKernel:
    def __init__(self, connection_file: Path):
        url = urlsplit(connection_file.read_text(encoding="utf-8-sig").strip())
        if (url.scheme != "https" or url.hostname != "kkb-production.jupyter-proxy.kaggle.net"
                or url.username or url.password or url.query or url.fragment or url.port):
            raise ValueError("Expected the HTTPS Kaggle Jupyter proxy URL")
        root = url.geturl().rstrip("/")
        response = requests.get(root + "/api/kernels", timeout=15, allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f"Kaggle kernel listing returned HTTP {response.status_code}")
        kernels = response.json()
        if len(kernels) != 1:
            raise RuntimeError(f"Expected one active notebook kernel, found {len(kernels)}")
        kernel = str(uuid.UUID(kernels[0]["id"]))
        self.session = str(uuid.uuid4())
        self.connection = websocket.create_connection(
            "wss:" + root[6:] + f"/api/kernels/{kernel}/channels?session_id={self.session}",
            timeout=15, redirect_limit=0,
        )

    def close(self):
        self.connection.close()

    def execute(self, code: str, *, timeout: float = 180) -> str:
        message_id = uuid.uuid4().hex
        request = {
            "header": {"msg_id": message_id, "username": "spark-controller",
                       "session": self.session, "date": datetime.now(timezone.utc).isoformat(),
                       "msg_type": "execute_request", "version": "5.3"},
            "parent_header": {}, "metadata": {}, "channel": "shell", "buffers": [],
            "content": {"code": code, "silent": False, "store_history": False,
                        "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
        }
        self.connection.send(json.dumps(request))
        deadline = time.monotonic() + timeout
        finished = replied = False
        output = []
        while not (finished and replied):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Kaggle kernel execution timed out")
            self.connection.settimeout(min(remaining, 10))
            try:
                raw = self.connection.recv()
            except websocket.WebSocketTimeoutException:
                continue
            if not raw:
                raise RuntimeError("Kaggle kernel connection closed")
            event = json.loads(raw)
            if event.get("parent_header", {}).get("msg_id") != message_id:
                continue
            kind = event["header"]["msg_type"]
            content = event["content"]
            if kind == "status" and content["execution_state"] == "idle":
                finished = True
            elif kind == "execute_reply":
                replied = True
                if content["status"] != "ok":
                    raise RuntimeError(f"Kaggle execution failed: {content.get('ename', content['status'])}")
            elif kind == "stream" and content.get("name") == "stdout":
                output.append(content["text"])
        return "".join(output)

    def result(self, code: str, *, timeout: float = 180):
        output = self.execute(code, timeout=timeout)
        lines = [line.removeprefix("SPARK_RESULT ") for line in output.splitlines()
                 if line.startswith("SPARK_RESULT ")]
        if len(lines) != 1:
            raise RuntimeError("Kaggle call did not return one result")
        return json.loads(lines[0])
