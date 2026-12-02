# SPDX-License-Identifier: Apache-2.0
# Spark XML-KV argument parsing adapted from the vLLM Spark plugin.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass

from .model import Sample, prompt_ids, sample
from .traces import InvalidTrace

TOOL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
ARGUMENT = re.compile(r"<arg_key>(.*?)</arg_key><arg_value>(.*?)</arg_value>", re.DOTALL)


def convert_value(value: str, declared_type: str) -> object:
    if value.lower() == "null":
        return None
    try:
        if declared_type in {"string", "str", "text"}:
            return value
        if declared_type in {"integer", "int"}:
            return int(value)
        if declared_type in {"number", "float"}:
            number = float(value)
            return int(number) if number.is_integer() else number
        if declared_type in {"boolean", "bool"}:
            normalized = value.strip().lower()
            if normalized in {"true", "false", "0", "1"}:
                return normalized in {"true", "1"}
        return json.loads(value)
    except (TypeError, ValueError):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value


def format_reply(text: str, tools: list[dict], response_id: str, *, thinking: bool = False) -> dict:
    reasoning = None
    if thinking:
        # The Spark template opens the thinking block in the prompt.
        reasoning, delimiter, content = text.partition("</think>")
        text = content if delimiter else ""
    schemas = {tool["function"]["name"]: tool["function"].get("parameters", {})
               for tool in tools}
    calls = []

    def extract(match: re.Match) -> str:
        body = match.group(1)
        name = body.partition("<arg_key>")[0].strip()
        if name not in schemas:
            return match.group(0)
        properties = schemas[name].get("properties", {})
        args = {}
        for key, value in ARGUMENT.findall(body):
            if key:
                schema = properties.get(key, {})
                declared = schema.get("type") if isinstance(schema, dict) else None
                args[key] = convert_value(value, declared if isinstance(declared, str) else "string")
        try:
            arguments = json.dumps(args, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except ValueError:
            return match.group(0)
        index = len(calls)
        calls.append({"id": f"call_{response_id}_{index}", "type": "function",
                      "function": {"name": name, "arguments": arguments}})
        return ""

    reply = {"role": "assistant", "content": TOOL_BLOCK.sub(extract, text)}
    if reasoning:
        reply["reasoning_content"] = reasoning
    if calls:
        reply["tool_calls"] = calls
    return reply


@dataclass(frozen=True)
class EngineReply:
    sample: Sample
    policy: str
    request_id: str
    response: dict
    elapsed_seconds: float


class SparkChat:
    """Buffered OpenAI Chat engine for a trusted OpenEnv capture broker."""

    def __init__(self, policy, tokenizer, *, revision: str, context_limit: int = 12288,
                 turn_limit: int = 768, enable_thinking: bool = False,
                 reasoning_effort: str = "high"):
        self.policy = policy
        self.tokenizer = tokenizer
        self.revision = revision
        self.context_limit = context_limit
        self.turn_limit = turn_limit
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self.lock = threading.Lock()

    def complete(self, request: dict, *, seed: int, call_index: int) -> EngineReply:
        neutral = {
            "temperature": {1, None}, "top_p": {1, None}, "top_k": {0, -1, None},
            "repetition_penalty": {1, None}, "frequency_penalty": {0, None},
            "presence_penalty": {0, None}, "min_p": {0, None}, "n": {1, None},
            "top_logprobs": {0, None}, "seed": {None, seed},
        }
        for field, allowed in neutral.items():
            if request.get(field) not in allowed:
                raise InvalidTrace(f"Unsupported sampling parameter: {field}")
        if (request.get("stream") or request.get("stop") or request.get("logit_bias")
                or request.get("tool_choice") not in (None, "auto")
                or request.get("response_format") not in (None, {"type": "text"})):
            raise InvalidTrace("Request requires an unsupported engine feature")
        tools = request.get("tools") or []
        maximum = request.get("max_completion_tokens") or request.get("max_tokens") or self.turn_limit
        if type(maximum) is not int or maximum < 1:
            raise InvalidTrace("Invalid completion limit")
        prompt = prompt_ids(self.tokenizer, request["messages"], tools,
                            enable_thinking=self.enable_thinking,
                            reasoning_effort=self.reasoning_effort)
        available = self.context_limit - len(prompt)
        if available < 1:
            raise InvalidTrace("Prompt exceeds the configured model context limit")
        call_seed = int.from_bytes(hashlib.sha256(f"{seed}:{call_index}".encode()).digest()[:8], "big")
        request_id = hashlib.sha256(
            f"{self.revision}:{seed}:{call_index}".encode()
        ).hexdigest()[:20]
        with self.lock:
            started = time.monotonic()
            generated = sample(self.policy, self.tokenizer, prompt, seed=call_seed,
                               max_new_tokens=min(maximum, self.turn_limit, available),
                               context_limit=self.context_limit)
            elapsed = time.monotonic() - started
        message = format_reply(generated.text, tools, request_id, thinking=self.enable_thinking)
        finish = "tool_calls" if message.get("tool_calls") and generated.stop == "stop" else generated.stop
        output = {"index": 0, "message": message, "finish_reason": finish, "logprobs": None}
        if request.get("return_token_ids"):
            output["token_ids"] = list(generated.output_ids)
        if request.get("logprobs"):
            output["logprobs"] = {"content": [
                {"token": f"token_id:{token}", "logprob": logprob, "bytes": None, "top_logprobs": []}
                for token, logprob in zip(generated.output_ids, generated.logprobs, strict=True)
            ]}
        response = {
            "id": f"chatcmpl-{request_id}", "object": "chat.completion",
            "model": request["model"], "choices": [output], "system_fingerprint": self.revision,
            "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(generated.output_ids),
                      "total_tokens": len(prompt) + len(generated.output_ids)},
        }
        if request.get("return_token_ids"):
            response["prompt_token_ids"] = list(prompt)
        return EngineReply(generated, self.revision, request_id, response, elapsed)
