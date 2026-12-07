#!/usr/bin/env python3
"""Authenticated OpenAI + Anthropic /v1/messages wrapper over MiaAI's serve_openai.py.

Loads MiaAI's ExLlamaV3 OpenAI server (`tools/serve_openai.py` from
`MiaAI-Lab/Qwen3.8-27B-16gb-NVIDIA-GPUs-one-click-install`) in-process without
modifying the pinned upstream repository, while adding:

1. Constant-time API-key authentication via the `TENSORFOLD_API_KEY` environment
   variable (accepting both `Authorization: Bearer <key>` and `x-api-key: <key>`
   on `/v1/*`; `GET /health` remains unauthenticated for tunnel probes).
2. Case-preserving `--model_id` (e.g. `Cyber-Frost-35B-EXL3`, `Qwen4-35B-EXL3`).
3. Tool-call ID preservation in `normalize_messages()` so Qwen4's
   `chat_template.jinja` can pair `tool_calls` with `role: "tool"` responses.
4. Native Anthropic `POST /v1/messages` (non-streaming and SSE streaming,
   including `thinking`, `text`, `tool_use`, `tool_result`, and base64/URL
   images) and `POST /v1/messages/count_tokens` for Claude Code (`colabccc`).

All pure helper functions are importable without `aiohttp`, `torch`, or
`exllamav3` installed so workstation unit tests run offline.
"""

from __future__ import annotations

import hmac
import importlib
import inspect
import json
import os
import sys
import threading
import traceback
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def extract_api_key(headers: Mapping[str, str]) -> str | None:
    """Extract Bearer or x-api-key credential from case-insensitive HTTP headers."""
    lowered = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    x_api_key = lowered.get("x-api-key")
    if x_api_key:
        return x_api_key
    auth = lowered.get("authorization")
    if auth:
        parts = auth.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    return None


def has_disallowed_browser_origin(headers: Mapping[str, str]) -> bool:
    """Reject web browser http(s)/null Origin or cross-site requests against loopback."""
    if os.environ.get("EXL3_ALLOW_BROWSER_ORIGIN") == "1":
        return False
    lowered = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    origin = lowered.get("origin", "")
    if origin:
        low_origin = origin.lower()
        if low_origin == "null" or low_origin.startswith(("http://", "https://")):
            return True
    sec_fetch_site = lowered.get("sec-fetch-site", "").lower()
    return sec_fetch_site == "cross-site"


def is_authorized(
    path: str,
    headers: Mapping[str, str],
    expected_key: str,
    *,
    allow_empty_key: bool = False,
) -> bool:
    """Return True when the route is public (/health) or headers match expected_key.

    Fails closed when expected_key is empty unless allow_empty_key=True, and
    rejects web browser Origin / cross-site requests.
    """
    if has_disallowed_browser_origin(headers):
        return False
    clean_path = path.split("?", 1)[0]
    if clean_path == "/health":
        return True
    if not expected_key:
        return allow_empty_key
    presented = extract_api_key(headers)
    if not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected_key.encode("utf-8"))


def normalize_messages_preserve_id(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI chat history while preserving tool_call `id` and `type`.

    Upstream `serve_openai.normalize_messages` drops `"id"` from assistant
    `tool_calls`, but Qwen4's `chat_template.jinja` inspects `call.get('id')`
    to keep multi-tool histories aligned with `role: "tool"` results.
    """
    out: list[dict[str, Any]] = []
    for raw_msg in messages:
        msg = dict(raw_msg)
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            calls: list[dict[str, Any]] = []
            for idx, call in enumerate(msg["tool_calls"]):
                fn = dict(call.get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        args = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except ValueError:
                        args = {}
                elif not isinstance(args, dict):
                    args = {}
                fn["arguments"] = args
                norm_call: dict[str, Any] = {
                    "type": call.get("type") or "function",
                    "function": fn,
                }
                call_id = call.get("id")
                if call_id:
                    norm_call["id"] = str(call_id)
                else:
                    norm_call["id"] = f"call_{idx}"
                calls.append(norm_call)
            msg["tool_calls"] = calls
        out.append(msg)
    return out


def _flatten_text_blocks(content: Any, sep: str = "\n") -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype == "text":
                    parts.append(str(item.get("text", "")))
                elif itype == "tool_reference":
                    tname = item.get("tool_name") or item.get("name") or ""
                    if tname:
                        parts.append(f"Tool loaded: {tname}")
                elif itype == "document":
                    src = item.get("source")
                    if isinstance(src, dict) and src.get("type") == "text" and src.get("data"):
                        parts.append(str(src["data"]))
                elif "text" in item:
                    parts.append(str(item["text"]))
        return sep.join(p for p in parts if p)
    return str(content)


def _anthropic_image_to_openai_part(block: dict[str, Any]) -> dict[str, Any] | None:
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    src_type = source.get("type")
    if src_type == "base64":
        media_type = source.get("media_type") or "image/png"
        data = source.get("data") or ""
        if not data:
            return None
        return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}
    if src_type == "url" and source.get("url"):
        return {"type": "image_url", "image_url": {"url": str(source["url"])}}
    return None


_EFFORT_MAP: dict[str, str] = {
    "max": "xhigh",
    "xhigh": "xhigh",
    "high": "high",
    "medium": "high",
    "low": "low",
    "minimal": "low",
    "none": "none",
    "off": "none",
}


def anthropic_to_openai_request(
    body: dict[str, Any],
    default_model: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Translate an Anthropic /v1/messages payload into an OpenAI chat payload."""
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        return None, "`messages` (non-empty list) is required"

    oai_messages: list[dict[str, Any]] = []
    system_text = _flatten_text_blocks(body.get("system"), sep="\n\n")
    if system_text:
        oai_messages.append({"role": "system", "content": system_text})

    for msg in raw_messages:
        if not isinstance(msg, dict):
            return None, "each message must be an object"
        role = str(msg.get("role") or "")
        content = msg.get("content")
        if role in ("system", "developer"):
            sys_msg = _flatten_text_blocks(content, sep="\n\n")
            if sys_msg:
                oai_messages.append({"role": "system", "content": sys_msg})
            continue
        if role not in ("user", "assistant"):
            return None, f"unsupported Anthropic role: {role!r}"

        if isinstance(content, str):
            oai_messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            oai_messages.append({"role": role, "content": "" if content is None else str(content)})
            continue

        if role == "user":
            text_and_media: list[dict[str, Any]] = []
            tool_results: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    text_and_media.append({"type": "text", "text": str(block)})
                    continue
                btype = block.get("type")
                if btype == "tool_result":
                    raw_res = block.get("content")
                    tool_text = _flatten_text_blocks(raw_res)
                    if block.get("is_error"):
                        tool_text = f"Tool error: {tool_text}" if tool_text else "Tool error"
                    tool_images: list[dict[str, Any]] = []
                    if isinstance(raw_res, list):
                        for sub in raw_res:
                            if isinstance(sub, dict) and sub.get("type") == "image":
                                img_part = _anthropic_image_to_openai_part(sub)
                                if img_part is not None:
                                    tool_images.append(img_part)
                    tool_results.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(block.get("tool_use_id") or ""),
                            "content": tool_text,
                        }
                    )
                    text_and_media.extend(tool_images)
                elif btype == "text":
                    text_and_media.append({"type": "text", "text": str(block.get("text", ""))})
                elif btype == "image":
                    img_part = _anthropic_image_to_openai_part(block)
                    if img_part is not None:
                        text_and_media.append(img_part)
                elif btype == "document":
                    doc_text = _flatten_text_blocks([block])
                    if doc_text:
                        text_and_media.append({"type": "text", "text": doc_text})

            oai_messages.extend(tool_results)
            if text_and_media:
                if all(p.get("type") == "text" for p in text_and_media):
                    joined = "\n".join(str(p.get("text", "")) for p in text_and_media)
                    oai_messages.append({"role": "user", "content": joined})
                else:
                    oai_messages.append({"role": "user", "content": text_and_media})
        else:
            text_parts: list[str] = []
            thoughts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for idx, block in enumerate(content):
                if not isinstance(block, dict):
                    text_parts.append(str(block))
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text", "")))
                elif btype == "thinking":
                    ttext = str(block.get("thinking") or "")
                    if ttext:
                        thoughts.append(ttext)
                elif btype in ("tool_use", "server_tool_use"):
                    raw_input = block.get("input")
                    if isinstance(raw_input, str):
                        args_str = raw_input
                    else:
                        args_str = json.dumps(raw_input if isinstance(raw_input, dict) else {}, ensure_ascii=False)
                    tool_calls.append(
                        {
                            "id": str(block.get("id") or f"toolu_{idx}"),
                            "type": "function",
                            "function": {
                                "name": str(block.get("name") or ""),
                                "arguments": args_str,
                            },
                        }
                    )
                # `redacted_thinking` and provider-only metadata blocks are ignored gracefully.
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(p for p in text_parts if p) or None,
            }
            if thoughts:
                assistant_msg["reasoning_content"] = "\n".join(thoughts)
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            elif assistant_msg["content"] is None:
                assistant_msg["content"] = ""
            oai_messages.append(assistant_msg)

    oai_req: dict[str, Any] = {
        "model": str(body.get("model") or default_model),
        "messages": oai_messages,
        "max_tokens": int(body.get("max_tokens") or 4096),
        "stream": bool(body.get("stream", False)),
    }
    if "temperature" in body and body["temperature"] is not None:
        oai_req["temperature"] = float(body["temperature"])
    if "top_p" in body and body["top_p"] is not None:
        oai_req["top_p"] = float(body["top_p"])
    if "top_k" in body and body["top_k"] is not None:
        oai_req["top_k"] = int(body["top_k"])
    if body.get("stop_sequences"):
        stop_seqs = body["stop_sequences"]
        if isinstance(stop_seqs, str):
            oai_req["stop"] = [stop_seqs]
        elif isinstance(stop_seqs, list):
            oai_req["stop"] = [str(s) for s in stop_seqs]

    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        oai_tools: list[dict[str, Any]] = []
        for tool in raw_tools:
            if not isinstance(tool, dict) or not tool.get("name"):
                continue
            if tool.get("type") not in (None, "custom") and "input_schema" not in tool:
                continue
            oai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(tool["name"]),
                        "description": str(tool.get("description") or ""),
                        "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )
        if oai_tools:
            oai_req["tools"] = oai_tools

    raw_tc = body.get("tool_choice")
    if isinstance(raw_tc, dict):
        tc_type = raw_tc.get("type")
        if tc_type == "auto":
            oai_req["tool_choice"] = "auto"
        elif tc_type == "none":
            oai_req["tool_choice"] = "none"
        elif tc_type == "any":
            oai_req["tool_choice"] = "required"
        elif tc_type == "tool" and raw_tc.get("name"):
            oai_req["tool_choice"] = {
                "type": "function",
                "function": {"name": str(raw_tc["name"])},
            }

    out_cfg = body.get("output_config") if isinstance(body.get("output_config"), dict) else {}
    raw_effort = str(out_cfg.get("effort") or body.get("effort") or "").strip().lower()
    mapped_effort = _EFFORT_MAP.get(raw_effort)

    raw_thinking = body.get("thinking")
    t_type = str(raw_thinking.get("type") or "").lower() if isinstance(raw_thinking, dict) else ""
    if t_type == "disabled":
        oai_req["chat_template_kwargs"] = {"enable_thinking": False}
        oai_req["reasoning_effort"] = "none"
    elif t_type in ("enabled", "adaptive"):
        oai_req["chat_template_kwargs"] = {"enable_thinking": True}
        if mapped_effort and mapped_effort != "none":
            oai_req["reasoning_effort"] = mapped_effort
    elif mapped_effort:
        oai_req["reasoning_effort"] = mapped_effort
        if mapped_effort == "none":
            oai_req["chat_template_kwargs"] = {"enable_thinking": False}

    return oai_req, None


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except ValueError:
            return {}
    return {}


def map_finish_reason_to_anthropic(finish_reason: str | None, has_tool_calls: bool) -> str:
    """Convert OpenAI finish_reason to Anthropic stop_reason."""
    if has_tool_calls or finish_reason == "tool_calls":
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    return "end_turn"


def openai_to_anthropic_response(
    *,
    model: str,
    reasoning: str,
    content: str,
    tool_calls: list[dict[str, Any]] | None,
    finish_reason: str | None,
    prompt_tokens: int,
    completion_tokens: int,
    msg_id: str | None = None,
) -> dict[str, Any]:
    """Build an Anthropic `/v1/messages` JSON response body."""
    blocks: list[dict[str, Any]] = []
    if reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning, "signature": ""})
    if content:
        blocks.append({"type": "text", "text": content})
    calls = tool_calls or []
    for idx, call in enumerate(calls):
        fn = call.get("function") or {}
        call_id = str(call.get("id") or f"toolu_{uuid.uuid4().hex[:12]}_{idx}")
        blocks.append(
            {
                "type": "tool_use",
                "id": call_id,
                "name": str(fn.get("name") or ""),
                "input": _parse_tool_arguments(fn.get("arguments")),
            }
        )
    if not blocks:
        blocks.append({"type": "text", "text": ""})

    return {
        "id": msg_id or f"msg_{uuid.uuid4().hex[:18]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": map_finish_reason_to_anthropic(finish_reason, bool(calls)),
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(prompt_tokens),
            "output_tokens": int(completion_tokens),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


def format_anthropic_sse_event(event: str, payload: dict[str, Any]) -> str:
    """Format a single Anthropic Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def format_anthropic_sse_events(response: dict[str, Any]) -> list[str]:
    """Serialize a complete Anthropic message response into Anthropic SSE frames."""
    frames: list[str] = []
    usage = response.get("usage") or {}
    in_toks = int(usage.get("input_tokens") or 0)
    out_toks = int(usage.get("output_tokens") or 0)

    frames.append(
        format_anthropic_sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": response["id"],
                    "type": "message",
                    "role": "assistant",
                    "model": response["model"],
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": in_toks,
                        "output_tokens": 0,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                    },
                },
            },
        )
    )

    for index, block in enumerate(response.get("content") or []):
        btype = block.get("type")
        if btype == "thinking":
            frames.append(
                format_anthropic_sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {"type": "thinking", "thinking": ""},
                    },
                )
            )
            frames.append(
                format_anthropic_sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "thinking_delta", "thinking": block.get("thinking", "")},
                    },
                )
            )
            frames.append(
                format_anthropic_sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "signature_delta", "signature": str(block.get("signature") or "")},
                    },
                )
            )
            frames.append(
                format_anthropic_sse_event(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": index},
                )
            )
        elif btype == "tool_use":
            frames.append(
                format_anthropic_sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {
                            "type": "tool_use",
                            "id": block["id"],
                            "name": block["name"],
                            "input": {},
                        },
                    },
                )
            )
            partial = json.dumps(block.get("input") or {}, ensure_ascii=False)
            frames.append(
                format_anthropic_sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "input_json_delta", "partial_json": partial},
                    },
                )
            )
            frames.append(
                format_anthropic_sse_event(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": index},
                )
            )
        else:
            frames.append(
                format_anthropic_sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            )
            frames.append(
                format_anthropic_sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "text_delta", "text": block.get("text", "")},
                    },
                )
            )
            frames.append(
                format_anthropic_sse_event(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": index},
                )
            )

    frames.append(
        format_anthropic_sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": response.get("stop_reason") or "end_turn",
                    "stop_sequence": response.get("stop_sequence"),
                },
                "usage": {
                    "input_tokens": in_toks,
                    "output_tokens": out_toks,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                },
            },
        )
    )
    frames.append(format_anthropic_sse_event("message_stop", {"type": "message_stop"}))
    return frames


def estimate_anthropic_input_tokens(body: dict[str, Any], tokenizer: Any = None) -> int:
    """Estimate input token count for `/v1/messages/count_tokens`."""
    serialized = json.dumps(
        {
            "system": body.get("system"),
            "messages": body.get("messages"),
            "tools": body.get("tools"),
        },
        ensure_ascii=False,
    )
    if tokenizer is not None:
        try:
            encoded = tokenizer.encode(serialized, add_bos=False)
            if hasattr(encoded, "shape"):
                return int(encoded.shape[-1])
            return len(encoded)
        except Exception:  # noqa: BLE001
            return max(1, len(serialized) // 4)
    return max(1, len(serialized) // 4)


def _extract_gateway_args(argv: list[str]) -> tuple[str | None, str | None, list[str]]:
    """Strip `--kit-dir <path>` and capture exact `--model_id` without altering other args."""
    kit_dir: str | None = None
    exact_model_id: str | None = None
    forwarded: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--kit-dir":
            if i + 1 >= len(argv):
                raise SystemExit("exl3_gateway.py: --kit-dir requires a path")
            kit_dir = argv[i + 1]
            i += 2
            continue
        if arg.startswith("--kit-dir="):
            kit_dir = arg.split("=", 1)[1]
            i += 1
            continue
        if arg == "--model_id" and i + 1 < len(argv):
            exact_model_id = argv[i + 1]
            forwarded.extend([arg, argv[i + 1]])
            i += 2
            continue
        if arg.startswith("--model_id="):
            exact_model_id = arg.split("=", 1)[1]
            forwarded.append(arg)
            i += 1
            continue
        forwarded.append(arg)
        i += 1
    return kit_dir, exact_model_id, forwarded


def _install_gateway_hooks(serve_openai: Any, exact_model_id: str | None) -> None:
    """Attach auth middleware, exact model ID, tool-call ID fix, and Anthropic endpoints."""
    import asyncio

    from aiohttp import web

    expected_key = os.environ.get("TENSORFOLD_API_KEY") or os.environ.get("VLLM_API_KEY") or ""
    allow_unauth = os.environ.get("ALLOW_UNAUTHENTICATED") == "1"
    if not expected_key and not allow_unauth:
        raise SystemExit("exl3_gateway.py: TENSORFOLD_API_KEY must be non-empty (or set ALLOW_UNAUTHENTICATED=1)")
    serve_openai.normalize_messages = normalize_messages_preserve_id

    @web.middleware
    async def auth_middleware(request: Any, handler: Any) -> Any:
        if has_disallowed_browser_origin(request.headers):
            return web.json_response(
                {
                    "type": "error",
                    "error": {
                        "type": "permission_error",
                        "message": "Browser Origin requests are not permitted",
                    },
                },
                status=403,
            )
        if not is_authorized(
            request.path,
            request.headers,
            expected_key,
            allow_empty_key=allow_unauth,
        ):
            return web.json_response(
                {
                    "type": "error",
                    "error": {
                        "type": "authentication_error",
                        "message": "Invalid or missing API key",
                    },
                },
                status=401,
            )
        return await handler(request)

    async def handle_count_tokens(request: Any) -> Any:
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return web.json_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": "invalid JSON"}},
                status=400,
            )
        tokens = estimate_anthropic_input_tokens(body, request.app.get("tokenizer"))
        return web.json_response({"input_tokens": tokens})

    async def handle_messages(request: Any) -> Any:
        app = request.app
        generator, tokenizer = app["generator"], app["tokenizer"]
        try:
            body = await request.json()
        except web.HTTPRequestEntityTooLarge:
            return web.json_response(
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": f"request body exceeds {app['max_body_mb']} MiB limit",
                    },
                },
                status=413,
            )
        except Exception:  # noqa: BLE001
            return web.json_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": "invalid JSON"}},
                status=400,
            )

        oai_body, conv_err = anthropic_to_openai_request(body, default_model=serve_openai.MODEL_ID)
        if conv_err or oai_body is None:
            return web.json_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": conv_err or "invalid request"}},
                status=400,
            )

        req, parse_err = serve_openai.parse_request(oai_body)
        if parse_err:
            return web.json_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": parse_err}},
                status=400,
            )

        msg_id = f"msg_{uuid.uuid4().hex[:18]}"
        if not req["stream"]:
            try:
                _text, calls, finish, ptoks, otoks, reasoning, content = await asyncio.to_thread(
                    serve_openai.generate_full,
                    generator,
                    tokenizer,
                    req["messages"],
                    req["max_tokens"],
                    req["temperature"],
                    req["top_p"],
                    req["top_k"],
                    req["seed"],
                    req["tools"],
                    req["tool_choice"],
                    req["stop"],
                    None,
                    req["enable_thinking"],
                    None,
                    req["reasoning_effort"],
                    rid=msg_id,
                )
            except (AssertionError, ValueError) as exc:
                return web.json_response(
                    {"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}},
                    status=400,
                )
            payload = openai_to_anthropic_response(
                model=req["model_id"],
                reasoning=reasoning,
                content=content,
                tool_calls=calls,
                finish_reason=finish,
                prompt_tokens=ptoks,
                completion_tokens=otoks,
                msg_id=msg_id,
            )
            return web.json_response(payload)

        # ---- Anthropic SSE streaming ----
        resp = web.StreamResponse(
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
        )
        await resp.prepare(request)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        gone = threading.Event()
        forced_choice = req["tool_choice"] not in (None, "auto", "none")

        def on_text(chunk: str) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ("delta", chunk))

        def worker() -> None:
            try:
                _text, calls, finish, ptoks, otoks, reasoning, content = serve_openai.generate_full(
                    generator,
                    tokenizer,
                    req["messages"],
                    req["max_tokens"],
                    req["temperature"],
                    req["top_p"],
                    req["top_k"],
                    req["seed"],
                    req["tools"],
                    req["tool_choice"],
                    req["stop"],
                    on_text=None if forced_choice else on_text,
                    enable_thinking=req["enable_thinking"],
                    reasoning_effort=req["reasoning_effort"],
                    should_stop=gone.is_set,
                    rid=msg_id,
                    streaming=True,
                )
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    ("done", (calls, finish, reasoning, content, ptoks, otoks)),
                )
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))

        loop.run_in_executor(None, worker)

        async def write_event(event: str, data: dict[str, Any]) -> None:
            try:
                await resp.write(format_anthropic_sse_event(event, data).encode("utf-8"))
            except (ConnectionError, RuntimeError):
                gone.set()
                raise

        block_idx = -1
        active_block: str | None = None  # "thinking" | "text" | None
        in_think = bool(req["enable_thinking"])
        in_tool_xml = False
        pending = ""
        emitted_any_block = False

        async def open_block(kind: str) -> None:
            nonlocal block_idx, active_block, emitted_any_block
            if active_block == kind:
                return
            if active_block is not None:
                await close_active_block()
            block_idx += 1
            active_block = kind
            emitted_any_block = True
            cb = {"type": "thinking", "thinking": ""} if kind == "thinking" else {"type": "text", "text": ""}
            await write_event(
                "content_block_start",
                {"type": "content_block_start", "index": block_idx, "content_block": cb},
            )

        async def close_active_block() -> None:
            nonlocal active_block
            if active_block is not None:
                if active_block == "thinking":
                    await write_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": block_idx,
                            "delta": {"type": "signature_delta", "signature": ""},
                        },
                    )
                await write_event("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                active_block = None

        async def emit_delta(kind: str, text: str) -> None:
            if not text:
                return
            await open_block(kind)
            delta = (
                {"type": "thinking_delta", "thinking": text}
                if kind == "thinking"
                else {"type": "text_delta", "text": text}
            )
            await write_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": block_idx, "delta": delta},
            )

        async def flush_pending(final: bool = False) -> None:
            nonlocal pending, in_think, in_tool_xml
            think_close = "</think>"
            tool_open = "<tool_call>"
            while pending:
                if in_tool_xml:
                    pending = ""
                    return
                if in_think:
                    pos = pending.find(think_close)
                    if pos >= 0:
                        head = pending[:pos]
                        pending = pending[pos + len(think_close) :]
                        if head:
                            await emit_delta("thinking", head.lstrip("\n") if active_block is None else head)
                        await close_active_block()
                        in_think = False
                        continue
                    keep = 0 if final else len(think_close) - 1
                    if len(pending) > keep:
                        emit = pending[: len(pending) - keep]
                        pending = pending[len(pending) - keep :]
                        await emit_delta("thinking", emit)
                    return

                pos_tc = pending.find(tool_open)
                if pos_tc >= 0:
                    head = pending[:pos_tc]
                    if head:
                        await emit_delta("text", head)
                    await close_active_block()
                    pending = ""
                    in_tool_xml = True
                    return
                keep = 0 if final else len(tool_open) - 1
                if len(pending) > keep:
                    emit = pending[: len(pending) - keep]
                    pending = pending[len(pending) - keep :]
                    if active_block is None:
                        emit = emit.lstrip("\n")
                    if emit:
                        await emit_delta("text", emit)
                return

        async def watch_client() -> None:
            try:
                while not gone.is_set():
                    transport = request.transport
                    if transport is None or transport.is_closing():
                        gone.set()
                        return
                    await asyncio.sleep(0.2)
            except asyncio.CancelledError:
                pass

        watcher = asyncio.create_task(watch_client())
        est_in_toks = estimate_anthropic_input_tokens(body, tokenizer)
        try:
            await write_event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": req["model_id"],
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": est_in_toks,
                            "output_tokens": 0,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                        },
                    },
                },
            )
            await write_event("ping", {"type": "ping"})
            while True:
                try:
                    kind, payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                except TimeoutError:
                    await write_event("ping", {"type": "ping"})
                    continue
                if kind == "error":
                    await write_event(
                        "error",
                        {"type": "error", "error": {"type": "api_error", "message": str(payload)}},
                    )
                    break
                if kind == "delta":
                    pending += str(payload)
                    await flush_pending(final=False)
                elif kind == "done":
                    calls, finish, reasoning, content, ptoks, otoks = payload
                    await flush_pending(final=True)
                    await close_active_block()
                    if forced_choice or (not emitted_any_block and (reasoning or content)):
                        if reasoning:
                            await emit_delta("thinking", reasoning)
                            await close_active_block()
                        if content:
                            await emit_delta("text", content)
                            await close_active_block()
                    for idx, call in enumerate(calls or []):
                        fn = call.get("function") or {}
                        call_id = str(call.get("id") or f"toolu_{uuid.uuid4().hex[:12]}_{idx}")
                        block_idx += 1
                        emitted_any_block = True
                        await write_event(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": block_idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": call_id,
                                    "name": str(fn.get("name") or ""),
                                    "input": {},
                                },
                            },
                        )
                        partial = json.dumps(_parse_tool_arguments(fn.get("arguments")), ensure_ascii=False)
                        await write_event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {"type": "input_json_delta", "partial_json": partial},
                            },
                        )
                        await write_event("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                    if not emitted_any_block:
                        await open_block("text")
                        await close_active_block()
                    stop_reason = map_finish_reason_to_anthropic(finish, bool(calls))
                    await write_event(
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                            "usage": {
                                "input_tokens": int(ptoks),
                                "output_tokens": int(otoks),
                                "cache_creation_input_tokens": 0,
                                "cache_read_input_tokens": 0,
                            },
                        },
                    )
                    await write_event("message_stop", {"type": "message_stop"})
                    break
            await resp.write_eof()
        except (ConnectionError, RuntimeError):
            pass
        finally:
            gone.set()
            watcher.cancel()
        return resp

    orig_app_cls = serve_openai.web.Application

    def wrapped_application(*args: Any, **kwargs: Any) -> Any:
        if exact_model_id:
            serve_openai.MODEL_ID = exact_model_id.strip()
        middlewares = list(kwargs.get("middlewares") or [])
        middlewares.insert(0, auth_middleware)
        kwargs["middlewares"] = middlewares
        app = orig_app_cls(*args, **kwargs)
        app.router.add_post("/v1/messages", handle_messages)
        app.router.add_post("/messages", handle_messages)
        app.router.add_post("/v1/messages/count_tokens", handle_count_tokens)
        app.router.add_post("/messages/count_tokens", handle_count_tokens)
        return app

    serve_openai.web.Application = wrapped_application


def _patch_gated_residual_cls(gated_residual_cls: Any, torch_mod: Any, linear_cls: Any) -> bool:
    """Backport turboderp-org/exllamav3 PR #694 + 58d782b594e2 (2026-12-07).

    Reconstructs EXL3-quantized `input_mix_weight_{down,up}` projections into
    FP16 at load time when checkpoints omit unquantized `.weight` tensors
    (e.g. Mia-AiLab/Cyber-Frost-35B-EXL3-*). No-op once upstream wheel includes
    `_load_proj_weight`.
    """
    if hasattr(gated_residual_cls, "_load_proj_weight"):
        return False

    @staticmethod
    def _load_proj_weight(config: Any, key_prefix: str, device: Any) -> Any:
        stc = config.stc
        w_key = f"{key_prefix}.weight"
        if stc.has_tensor(w_key) or not stc.has_tensor_group(
            key_prefix, [["sv", "svh"], ["su", "suh"], "trellis"]
        ):
            return stc.get_tensor(w_key, device, no_defer=True, arena=False)

        dev = torch_mod.device(device)
        trellis_key = f"{key_prefix}.trellis"
        shape = stc.find_stc(trellis_key).get_tensor_meta(trellis_key)[trellis_key]["shape"]
        in_f, out_f = shape[0] * 16, shape[1] * 16
        recon_dev = (
            dev
            if dev.type != "cpu"
            else (torch_mod.device("cuda") if torch_mod.cuda.is_available() else dev)
        )
        with stc.eager_load():
            lin = linear_cls(config, key_prefix, in_f, out_f, qmap=None, pad_to=16)
            lin.load(recon_dev)
            try:
                w = lin.inner.get_weight_tensor().T.to(device=dev, dtype=torch_mod.half).contiguous()
            finally:
                lin.unload()
        return w

    def _patched_gr_load(
        self: Any,
        device: Any,
        keep_source_weights: bool = False,
        **kwargs: Any,
    ) -> None:
        super(gated_residual_cls, self).load(device, **kwargs)
        stc = self.config.stc
        self.norm_w_raw = stc.get_tensor(f"{self.key}.hc_norm.weight", device, no_defer=True)
        down = self._load_proj_weight(self.config, f"{self.key}.input_mix_weight_down", device)
        up = self._load_proj_weight(self.config, f"{self.key}.input_mix_weight_up", device)
        inject = (
            stc.get_tensor(
                f"{self.key}.block_inject_weight.weight",
                device,
                no_defer=True,
                arena=False,
            )
            if self.use_combine
            else None
        )
        self._prepare(down, up, inject, keep_source_weights)

    gated_residual_cls._load_proj_weight = _load_proj_weight
    gated_residual_cls.load = _patched_gr_load
    return True


def _apply_exllamav3_hotfixes() -> list[str]:
    """Apply pure-Python upstream ExLlamaV3 dev fixes needed on v1.7.0 wheels."""
    applied: list[str] = []
    try:
        import torch
        from exllamav3.modules.hyperconnections import GatedResidual
        from exllamav3.modules.linear import Linear
    except ImportError:
        return applied

    if _patch_gated_residual_cls(GatedResidual, torch, Linear):
        applied.append("gated_residual_exl3_load_pr694")

    try:
        from exllamav3.modules.arch_specific import qwen4_exp_mtp

        mtp_cls = qwen4_exp_mtp.Qwen4ExpMTPInputLayer
        src = inspect.getsource(mtp_cls.forward)
        if "mean(-1, keepdim = True)" in src or "mean(-1, keepdim=True)" in src:

            def _patched_mtp_forward(
                self: Any,
                x: Any,
                params: dict[str, Any],
                out_dtype: Any = None,
            ) -> Any:
                target_hidden = params.get("target_hidden")
                if target_hidden is None:
                    raise ValueError("Qwen4Exp MTP requires target_hidden")
                if target_hidden.shape[:-1] != x.shape:
                    raise ValueError(
                        f"Qwen4Exp MTP token/state shape mismatch: {tuple(x.shape)} vs {tuple(target_hidden.shape)}"
                    )
                bsz, seq = x.shape
                y = qwen4_exp_mtp.get_for_device(params, "target_hidden", self.device)
                stack = y.view(bsz, seq, self.hc_mult, self.hidden_size).float()
                # Match Qwen4 MTP reference (flat RMS across hc_mult * hidden_size, commit 180bd976b304).
                normed = (
                    stack
                    * torch.rsqrt(stack.pow(2).mean(dim=(-2, -1), keepdim=True) + self.rms_eps)
                    * self.norm_hidden_w
                )
                h = self.fc_hidden.forward(normed.half().contiguous(), params)

                if not self.attached_model().loaded_tp:
                    emb = self.attached_model().modules[0].forward(x, params, out_dtype=torch.half)
                else:
                    emb = self.attached_model().tp_producer.send(x)
                    emb = self.attached_model().tp_dispatch_master(
                        qwen4_exp_mtp.mp_model_forward_embedding, (emb, params)
                    ).half()
                emb = self.pre_fc_norm_embedding.forward(
                    qwen4_exp_mtp.to_device(emb, self.device), params
                )
                emb = self.fc_embedding.forward(emb, params)

                if self.stream_tap:
                    streams = h.float() + emb.float().unsqueeze(-2)
                else:
                    streams = (
                        (h.float().mean(dim=-2) + emb.float())
                        .unsqueeze(-2)
                        .expand(-1, -1, self.hc_mult, -1)
                    )
                return qwen4_exp_mtp.to2(streams.contiguous(), out_dtype, self.out_dtype)

            mtp_cls.forward = _patched_mtp_forward
            applied.append("qwen4_mtp_flat_rms_180bd976")
    except (ImportError, OSError, TypeError):
        pass

    return applied


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    kit_dir_str, exact_model_id, forwarded = _extract_gateway_args(raw_argv)
    if not kit_dir_str:
        raise SystemExit("Usage: exl3_gateway.py --kit-dir <path-to-exl3-kit> [serve_openai.py args...]")

    kit_dir = Path(kit_dir_str).resolve()
    tools_dir = kit_dir / "tools"
    if not (tools_dir / "serve_openai.py").is_file():
        raise SystemExit(f"exl3_gateway.py: missing {tools_dir / 'serve_openai.py'}")

    for path_entry in (str(tools_dir), str(kit_dir)):
        if path_entry not in sys.path:
            sys.path.insert(0, path_entry)

    applied = _apply_exllamav3_hotfixes()
    if applied:
        print(f" == exl3_gateway hotfixes: {', '.join(applied)}", flush=True)

    serve_openai = importlib.import_module("serve_openai")
    _install_gateway_hooks(serve_openai, exact_model_id)

    sys.argv = [str(tools_dir / "serve_openai.py"), *forwarded]
    try:
        serve_openai.main()
    except BaseException as exc:
        if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
            traceback.print_exc(file=sys.stdout)
            sys.stdout.flush()
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
