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
from .model import sample_batch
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
    queue_wait_seconds: float = 0.0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    batch_size: int = 1


class ContextLimitExceeded(InvalidTrace):
    def __init__(self, prompt_tokens: int, context_limit: int):
        self.prompt_tokens = prompt_tokens
        self.context_limit = context_limit
        super().__init__(f"Prompt has {prompt_tokens} tokens for a {context_limit}-token context; no output token fits")


@dataclass
class EpisodeSession:
    key: str
    seed: int
    revision: str
    token_budget: int
    replies: list[EngineReply]
    failed_calls: int = 0
    next_call_index: int = 0
    lock: threading.Lock | None = None
    episode_id: str = ""
    context_error: ContextLimitExceeded | None = None


class SparkChat:
    """Buffered OpenAI Chat engine for a trusted OpenEnv capture broker."""

    def __init__(self, policy, tokenizer, *, revision: str, context_limit: int = 12288,
                 turn_limit: int = 768, enable_thinking: bool = False,
                 reasoning_effort: str = "high", inference_backend: str = "hf"):
        self.policy = policy
        self.tokenizer = tokenizer
        self.revision = revision
        self.context_limit = context_limit
        self.turn_limit = turn_limit
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        if inference_backend not in ("hf", "l40s_cached"):
            raise ValueError("Unknown inference backend")
        self.inference_backend = inference_backend
        self.compute_lock = threading.RLock()
        self._bound_revision: str | None = None

    def bind_revision(self, revision: str) -> None:
        """Reject outstanding inputs from a policy whose weights have changed."""
        with self.compute_lock:
            self._bound_revision = revision

    def _prepare(self, request: dict, *, seed: int, call_index: int, revision: str) -> dict:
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
            raise ContextLimitExceeded(len(prompt), self.context_limit)
        call_seed = int.from_bytes(hashlib.sha256(f"{seed}:{call_index}".encode()).digest()[:8], "big")
        request_id = hashlib.sha256(
            f"{revision}:{seed}:{call_index}".encode()
        ).hexdigest()[:20]
        return {"request": request, "prompt": prompt, "seed": call_seed,
                "maximum": min(maximum, self.turn_limit, available),
                "request_id": request_id, "tools": tools, "revision": revision}

    def complete(self, request: dict, *, seed: int, call_index: int) -> EngineReply:
        reply = self.complete_batch([(request, seed, call_index, self.revision)])[0]
        if isinstance(reply, ContextLimitExceeded):
            raise reply
        return reply

    def complete_batch(self, requests: list[tuple]) -> list[EngineReply | ContextLimitExceeded]:
        prepared = []
        positions = []
        replies = {}
        for position, item in enumerate(requests):
            if len(item) not in (3, 4):
                raise ValueError("Inference item must include request, seed, call index, and optional revision")
            request, seed, call_index = item[:3]
            revision = item[3] if len(item) == 4 else self.revision
            try:
                prepared.append(self._prepare(request, seed=seed, call_index=call_index, revision=revision))
            except ContextLimitExceeded as error:
                replies[position] = error
            else:
                positions.append(position)
        replies.update(zip(positions, self._complete_prepared(prepared), strict=True))
        return [replies[position] for position in range(len(requests))]

    def _complete_prepared(self, prepared: list[dict]) -> list[EngineReply]:
        if not prepared:
            return []
        admitted = time.perf_counter()
        cached = self.inference_backend == "l40s_cached"
        batches = [list(range(len(prepared)))]
        generate_batch = sample_batch
        if cached:
            from .fast_decode import MAX_CACHED_PROMPT_TOKENS, prefill_batches, sample_cached

            batches = prefill_batches([len(item["prompt"]) for item in prepared],
                                      [item["revision"] for item in prepared],
                                      max_cached_prompt_tokens=MAX_CACHED_PROMPT_TOKENS)
            generate_batch = sample_cached
        generated_by_index = {}
        with self.compute_lock:
            if self._bound_revision is not None and any(
                    item["revision"] != self._bound_revision for item in prepared):
                raise InvalidTrace("Inference request belongs to a retired policy")
            for indices in batches:
                started = time.perf_counter()
                items = [prepared[index] for index in indices]
                if len(items) == 1:
                    item = items[0]
                    samples = [sample(self.policy, self.tokenizer, item["prompt"], seed=item["seed"],
                                      max_new_tokens=item["maximum"], context_limit=self.context_limit)]
                else:
                    samples = generate_batch(
                        self.policy, self.tokenizer, [item["prompt"] for item in items],
                        seeds=[item["seed"] for item in items],
                        max_new_tokens=[item["maximum"] for item in items],
                        context_limit=self.context_limit,
                    )
                elapsed = time.perf_counter() - started
                for index, generated in zip(indices, samples, strict=True):
                    generated_by_index[index] = (generated, elapsed / len(items), started - admitted, len(items))
        replies = []
        for index, item in enumerate(prepared):
            generated, elapsed, wait, batch_size = generated_by_index[index]
            request = item["request"]
            message = format_reply(generated.text, item["tools"], item["request_id"],
                                   thinking=self.enable_thinking)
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
                "id": f"chatcmpl-{item['request_id']}", "object": "chat.completion",
                "model": request["model"], "choices": [output],
                "system_fingerprint": item["revision"],
                "usage": {"prompt_tokens": len(generated.prompt_ids),
                          "completion_tokens": len(generated.output_ids),
                          "total_tokens": len(generated.prompt_ids) + len(generated.output_ids)},
            }
            if request.get("return_token_ids"):
                response["prompt_token_ids"] = list(generated.prompt_ids)
            replies.append(EngineReply(
                generated, item["revision"], item["request_id"], response, elapsed,
                queue_wait_seconds=wait,
                prefill_seconds=generated.prefill_seconds,
                decode_seconds=generated.decode_seconds,
                batch_size=batch_size,
            ))
        return replies
