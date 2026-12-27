"""Tool-calling prompt formatting and incremental streaming parser for ChatML, Llama-3, and Mistral."""

from __future__ import annotations

import base64
import binascii
import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Sequence

from .native import ImageInput

IMAGE_PLACEHOLDER_TOKEN = "<|content_image|>"
_SAFE_ROLE_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Prioritize accuracy over guessing: if information cannot be found or verified from "
    "the available context or tool output, state that plainly instead of assuming, "
    "inferring, extrapolating, or fabricating details."
)


def _safe_role(raw_role: Any, default: str = "user") -> str:
    if raw_role is None:
        return default
    role = str(raw_role)
    if not _SAFE_ROLE_RE.match(role):
        raise ValueError(f"Invalid message role: {role!r}")
    return role


@dataclass(frozen=True)
class ParsedToolCall:
    index: int
    id: str
    name: str
    arguments: str  # JSON-encoded string per OpenAI spec

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            },
        }


def _decode_image_url_part(item: dict[str, Any]) -> ImageInput:
    raw_ref = item.get("image_url")
    if isinstance(raw_ref, dict):
        url = raw_ref.get("url")
    elif isinstance(raw_ref, str):
        url = raw_ref
    else:
        url = None
    if not isinstance(url, str) or not url.strip():
        raise ValueError("image_url content part requires a non-empty 'url'.")
    url = url.strip()
    low = url.lower()
    if low.startswith(("http://", "https://")):
        raise ValueError(
            "Remote image URLs (http/https) are not supported; pass a base64 data:image/...;base64,... URI."
        )
    if not low.startswith("data:"):
        raise ValueError(
            "Unsupported image_url format; expected a base64 data:image/...;base64,... URI."
        )
    comma = url.find(",")
    if comma < 0:
        raise ValueError("Malformed data URI in image_url (missing comma).")
    header = url[5:comma].lower()
    payload = url[comma + 1 :]
    if ";base64" not in header:
        raise ValueError("data URI in image_url must be base64-encoded.")
    mime = header.split(";", 1)[0].strip()
    if mime and not mime.startswith("image/"):
        raise ValueError(f"Unsupported image MIME type '{mime}'.")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 payload in image_url: {exc}") from exc
    if not raw:
        raise ValueError("Decoded image_url payload is empty.")
    return ImageInput(data=raw)


def extract_multimodal_content(content: Any) -> tuple[str, list[ImageInput]]:
    """Extract text with `<|content_image|>` markers and decoded `ImageInput` items
    from OpenAI string or multi-part content arrays.
    """
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if isinstance(content, list):
        parts: list[str] = []
        images: list[ImageInput] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype == "image_url":
                    images.append(_decode_image_url_part(item))
                    parts.append(IMAGE_PLACEHOLDER_TOKEN)
                elif itype in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text") or ""))
                elif "text" in item:
                    parts.append(str(item["text"]))
        return "".join(parts), images
    return str(content), []


def extract_text_content(content: Any) -> str:
    """Extract plain text from OpenAI string or multi-part content arrays."""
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
                if item.get("type") in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text") or ""))
                elif "text" in item:
                    parts.append(str(item["text"]))
        return "".join(parts)
    return str(content)


def _format_tool_schema_lines(tools: Sequence[dict[str, Any]]) -> str:
    return "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)


def _build_chatml_tool_system_section(
    tools: Sequence[dict[str, Any]],
    tool_choice: Any = None,
) -> str:
    header = (
        "\n\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        f"{_format_tool_schema_lines(tools)}\n"
        "</tools>\n\n"
        "For each function call, return a json object with function name and arguments "
        "within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>\n"
        "If a tool call fails or information cannot be found or verified, state plainly "
        "what is missing rather than guessing, fabricating details, or repeating the same failed call."
    )
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn = tool_choice.get("function") or {}
        if fn.get("name"):
            header += f"\n\nYou MUST call the function `{fn['name']}`."
    elif tool_choice == "required":
        header += "\n\nYou MUST call at least one tool from the list above."
    return header


def _serialize_assistant_tool_calls_xml(tool_calls: Sequence[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args_obj = raw_args
        else:
            args_obj = raw_args
        payload = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
        blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(blocks)


def format_openai_messages(
    chat_template: str,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    add_generation_prompt: bool = True,
) -> str:
    """Format OpenAI chat messages (including `tools`, `tool_calls`, and `role: 'tool'`)
    into the model's native chat template while preserving deterministic prefix layout
    for automatic LCP KV-cache reuse.
    """
    active_tools = list(tools) if (tools and tool_choice != "none") else []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be a JSON object.")
        _safe_role(msg.get("role"))
    tpl = (chat_template or "raw").lower()

    if tpl == "chatml":
        return _format_chatml(messages, active_tools, tool_choice, add_generation_prompt)
    if tpl == "llama3":
        return _format_llama3(messages, active_tools, tool_choice, add_generation_prompt)
    if tpl == "mistral":
        return _format_mistral(messages, active_tools, add_generation_prompt)
    if tpl == "gemma":
        return _format_gemma(messages, active_tools, tool_choice, add_generation_prompt)
    if tpl == "phi":
        return _format_phi(messages, active_tools, tool_choice, add_generation_prompt)
    if tpl == "inkling2":
        return _format_inkling2(messages, active_tools, tool_choice, add_generation_prompt)[0]
    return _format_raw(messages, active_tools, tool_choice)


def format_openai_messages_mm(
    chat_template: str,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    add_generation_prompt: bool = True,
) -> tuple[str, list[ImageInput]]:
    """Format OpenAI chat messages and extract any `image_url` attachments."""
    active_tools = list(tools) if (tools and tool_choice != "none") else []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be a JSON object.")
        _safe_role(msg.get("role"))
    tpl = (chat_template or "raw").lower()

    if tpl == "inkling2":
        return _format_inkling2(messages, active_tools, tool_choice, add_generation_prompt)

    normalized: list[dict[str, Any]] = []
    all_images: list[ImageInput] = []
    for msg in messages:
        text, imgs = extract_multimodal_content(msg.get("content"))
        if imgs:
            all_images.extend(imgs)
            copied = dict(msg)
            copied["content"] = text
            normalized.append(copied)
        else:
            normalized.append(msg)
    prompt = format_openai_messages(
        chat_template=chat_template,
        messages=normalized,
        tools=tools,
        tool_choice=tool_choice,
        add_generation_prompt=add_generation_prompt,
    )
    return prompt, all_images


def _split_inkling2_content_parts(content: Any) -> list[tuple[str, str | ImageInput]]:
    """Return ordered list of `('text', str)` and `('image', ImageInput)` segments."""
    if content is None:
        return []
    if isinstance(content, str):
        return [("text", content)]
    if isinstance(content, list):
        segs: list[tuple[str, str | ImageInput]] = []
        text_buf: list[str] = []
        for item in content:
            if isinstance(item, str):
                text_buf.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype == "image_url":
                    if text_buf:
                        joined = "".join(text_buf)
                        if joined:
                            segs.append(("text", joined))
                        text_buf.clear()
                    segs.append(("image", _decode_image_url_part(item)))
                elif itype in ("text", "input_text", "output_text"):
                    text_buf.append(str(item.get("text") or ""))
                elif "text" in item:
                    text_buf.append(str(item["text"]))
        if text_buf:
            joined = "".join(text_buf)
            if joined:
                segs.append(("text", joined))
        return segs
    return [("text", str(content))]


def _format_inkling2(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    tool_choice: Any,
    add_generation_prompt: bool,
) -> tuple[str, list[ImageInput]]:
    out: list[str] = []
    images: list[ImageInput] = []
    effort_emitted = False
    tools_section = (
        _build_chatml_tool_system_section(tools, tool_choice).lstrip() if tools else ""
    )

    for msg in messages:
        role = str(msg.get("role") or "user")
        if role == "developer":
            role = "system"
        if not effort_emitted and role != "system":
            sys_body = "Thinking effort level: 0.9"
            if tools_section:
                sys_body += "\n\n" + tools_section
                tools_section = ""
            out.append(f"<|message_system|><|content_text|>{sys_body}<|end_message|>")
            effort_emitted = True

        if role in ("assistant", "model"):
            role_tok = "<|message_model|>"
        elif role == "system":
            role_tok = "<|message_system|>"
        elif role == "tool":
            role_tok = "<|message_tool|>"
        else:
            role_tok = "<|message_user|>"

        segs = _split_inkling2_content_parts(msg.get("content"))
        has_img = any(kind == "image" for kind, _ in segs)
        if has_img and role in ("system", "assistant", "model"):
            raise ValueError(f"Image content is not supported in '{role}' messages for Inkling-2.")

        if role in ("assistant", "model"):
            content_text = "".join(val for kind, val in segs if kind == "text" and isinstance(val, str))
            tcs = msg.get("tool_calls") or []
            if tcs:
                tc_xml = _serialize_assistant_tool_calls_xml(tcs)
                body = f"{content_text}\n{tc_xml}" if content_text else tc_xml
            else:
                body = content_text
            out.append(f"{role_tok}<|content_text|>{body}<|end_message|><|content_model_end_sampling|>")
        elif has_img:
            for kind, val in segs:
                if kind == "image" and isinstance(val, ImageInput):
                    images.append(val)
                    out.append(f"{role_tok}{IMAGE_PLACEHOLDER_TOKEN}<|end_message|>")
                elif kind == "text" and isinstance(val, str) and val:
                    out.append(f"{role_tok}<|content_text|>{val}<|end_message|>")
        else:
            content_text = "".join(val for kind, val in segs if kind == "text" and isinstance(val, str))
            if role == "system" and tools_section:
                content_text = f"{content_text}\n\n{tools_section}" if content_text else tools_section
                tools_section = ""
            out.append(f"{role_tok}<|content_text|>{content_text}<|end_message|>")

    if not effort_emitted:
        sys_body = "Thinking effort level: 0.9"
        if tools_section:
            sys_body += "\n\n" + tools_section
        out.append(f"<|message_system|><|content_text|>{sys_body}<|end_message|>")
    elif tools_section:
        out.append(f"<|message_system|><|content_text|>{tools_section}<|end_message|>")

    if add_generation_prompt:
        out.append("<|message_model|>")
    return "".join(out), images


def _format_chatml(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    tool_choice: Any,
    add_generation_prompt: bool,
) -> str:
    # Collect leading system / developer messages so tools append cleanly once in the system block.
    sys_parts: list[str] = []
    rest: list[dict[str, Any]] = []
    seen_non_sys = False
    for msg in messages:
        role = str(msg.get("role") or "user")
        if role in ("system", "developer") and not seen_non_sys:
            txt = extract_text_content(msg.get("content"))
            if txt:
                sys_parts.append(txt)
        else:
            seen_non_sys = True
            rest.append(msg)

    out: list[str] = []
    if sys_parts or tools:
        sys_text = "\n\n".join(sys_parts) if sys_parts else DEFAULT_SYSTEM_PROMPT
        if tools:
            sys_text += _build_chatml_tool_system_section(tools, tool_choice)
        out.append(f"<|im_start|>system\n{sys_text}<|im_end|>\n")

    i = 0
    n = len(rest)
    while i < n:
        msg = rest[i]
        role = str(msg.get("role") or "user")
        if role == "developer":
            role = "system"

        if role == "tool":
            # Group consecutive tool responses into one user turn (official Qwen2.5 ChatML template).
            tool_blocks: list[str] = []
            while i < n and str(rest[i].get("role") or "") == "tool":
                t_content = extract_text_content(rest[i].get("content"))
                tool_blocks.append(f"<tool_response>\n{t_content}\n</tool_response>")
                i += 1
            joined = "\n".join(tool_blocks)
            out.append(f"<|im_start|>user\n{joined}<|im_end|>\n")
            continue

        content = extract_text_content(msg.get("content"))
        if role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs:
                tc_xml = _serialize_assistant_tool_calls_xml(tcs)
                body = f"{content}\n{tc_xml}" if content else tc_xml
            else:
                body = content
            out.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        else:
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        i += 1

    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
    return "".join(out)


def _format_llama3(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    tool_choice: Any,
    add_generation_prompt: bool,
) -> str:
    sys_parts: list[str] = []
    rest: list[dict[str, Any]] = []
    seen_non_sys = False
    for msg in messages:
        role = str(msg.get("role") or "user")
        if role in ("system", "developer") and not seen_non_sys:
            txt = extract_text_content(msg.get("content"))
            if txt:
                sys_parts.append(txt)
        else:
            seen_non_sys = True
            rest.append(msg)

    out: list[str] = ["<|begin_of_text|>"]
    if sys_parts or tools:
        sys_text = "\n\n".join(sys_parts) if sys_parts else DEFAULT_SYSTEM_PROMPT
        if tools:
            sys_text += _build_chatml_tool_system_section(tools, tool_choice)
        out.append(f"<|start_header_id|>system<|end_header_id|>\n\n{sys_text}<|eot_id|>")

    for msg in rest:
        role = str(msg.get("role") or "user")
        if role == "developer":
            role = "system"
        content = extract_text_content(msg.get("content"))
        if role == "tool":
            out.append(f"<|start_header_id|>ipython<|end_header_id|>\n\n{content}<|eot_id|>")
        elif role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs:
                tc_xml = _serialize_assistant_tool_calls_xml(tcs)
                body = f"{content}\n{tc_xml}" if content else tc_xml
            else:
                body = content
            out.append(f"<|start_header_id|>assistant<|end_header_id|>\n\n{body}<|eot_id|>")
        else:
            out.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")

    if add_generation_prompt:
        out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(out)


def _format_mistral(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    add_generation_prompt: bool,
) -> str:
    out: list[str] = []
    sys_prefix = ""
    tools_injected = False
    tools_block = (
        f"[AVAILABLE_TOOLS] {json.dumps(list(tools), ensure_ascii=False)} [/AVAILABLE_TOOLS]"
        if tools
        else ""
    )

    for msg in messages:
        role = str(msg.get("role") or "user")
        content = extract_text_content(msg.get("content"))
        if role in ("system", "developer"):
            sys_prefix += content + "\n\n"
        elif role == "user":
            prefix = tools_block if (tools_block and not tools_injected) else ""
            tools_injected = True
            out.append(f"{prefix}[INST] {sys_prefix}{content} [/INST]")
            sys_prefix = ""
        elif role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs:
                arr = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except json.JSONDecodeError:
                        args_obj = raw_args
                    arr.append({"name": fn.get("name", ""), "arguments": args_obj})
                tc_str = f"[TOOL_CALLS] {json.dumps(arr, ensure_ascii=False)}"
                body = f" {content}\n{tc_str}</s>" if content else f" {tc_str}</s>"
            else:
                body = f" {content}</s>"
            out.append(body)
        elif role == "tool":
            payload = json.dumps(
                {"call_id": msg.get("tool_call_id", ""), "content": content},
                ensure_ascii=False,
            )
            out.append(f"[TOOL_RESULTS] [{payload}] [/TOOL_RESULTS]")

    if not add_generation_prompt and not out:
        return ""
    return "".join(out)


def _format_gemma(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    tool_choice: Any,
    add_generation_prompt: bool,
) -> str:
    sys_parts: list[str] = []
    rest: list[dict[str, Any]] = []
    seen_non_sys = False
    for msg in messages:
        role = str(msg.get("role") or "user")
        if role in ("system", "developer") and not seen_non_sys:
            txt = extract_text_content(msg.get("content"))
            if txt:
                sys_parts.append(txt)
        else:
            seen_non_sys = True
            rest.append(msg)

    sys_prefix = "\n\n".join(sys_parts)
    if tools:
        sys_prefix = (sys_prefix + _build_chatml_tool_system_section(tools, tool_choice)).lstrip()
    if sys_prefix:
        sys_prefix += "\n\n"

    out: list[str] = ["<bos>"]
    for msg in rest:
        role = str(msg.get("role") or "user")
        content = extract_text_content(msg.get("content"))
        if role == "tool":
            out.append(f"<start_of_turn>user\n<tool_response>\n{content}\n</tool_response><end_of_turn>\n")
        elif role in ("assistant", "model"):
            tcs = msg.get("tool_calls") or []
            if tcs:
                tc_xml = _serialize_assistant_tool_calls_xml(tcs)
                body = f"{content}\n{tc_xml}" if content else tc_xml
            else:
                body = content
            out.append(f"<start_of_turn>model\n{body}<end_of_turn>\n")
        else:
            out.append(f"<start_of_turn>user\n{sys_prefix}{content}<end_of_turn>\n")
            sys_prefix = ""

    if add_generation_prompt:
        out.append("<start_of_turn>model\n")
    return "".join(out)


def _format_phi(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    tool_choice: Any,
    add_generation_prompt: bool,
) -> str:
    sys_parts: list[str] = []
    rest: list[dict[str, Any]] = []
    seen_non_sys = False
    for msg in messages:
        role = str(msg.get("role") or "user")
        if role in ("system", "developer") and not seen_non_sys:
            txt = extract_text_content(msg.get("content"))
            if txt:
                sys_parts.append(txt)
        else:
            seen_non_sys = True
            rest.append(msg)

    out: list[str] = []
    if sys_parts or tools:
        sys_text = "\n\n".join(sys_parts) if sys_parts else DEFAULT_SYSTEM_PROMPT
        if tools:
            sys_text += _build_chatml_tool_system_section(tools, tool_choice)
        out.append(f"<|system|>\n{sys_text}<|end|>\n")

    for msg in rest:
        role = str(msg.get("role") or "user")
        if role == "developer":
            role = "system"
        content = extract_text_content(msg.get("content"))
        if role == "tool":
            out.append(f"<|user|>\n<tool_response>\n{content}\n</tool_response><|end|>\n")
        elif role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs:
                tc_xml = _serialize_assistant_tool_calls_xml(tcs)
                body = f"{content}\n{tc_xml}" if content else tc_xml
            else:
                body = content
            out.append(f"<|assistant|>\n{body}<|end|>\n")
        else:
            out.append(f"<|{role}|>\n{content}<|end|>\n")

    if add_generation_prompt:
        out.append("<|assistant|>\n")
    return "".join(out)


def _format_raw(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]],
    tool_choice: Any,
) -> str:
    out: list[str] = []
    if tools:
        out.append(_build_chatml_tool_system_section(tools, tool_choice).lstrip() + "\n")
    for msg in messages:
        out.append(extract_text_content(msg.get("content")) + "\n")
    return "".join(out)


# ============================================================================
# Incremental Streaming Tool-Call Parser
# ============================================================================


def _new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


_STRICT_TOOL_KEYS = frozenset({"name", "arguments", "parameters"})
_STRICT_ALT_KEYS = frozenset({"tool", "args", "arguments", "parameters"})
_STRICT_OPENAI_KEYS = frozenset({"type", "id", "function"})


def _strip_optional_fence(raw: str) -> str:
    s = raw.strip()
    if not s.startswith("```"):
        return s
    nl = s.find("\n")
    if nl < 0:
        return s
    body = s[nl + 1 :]
    if body.rstrip().endswith("```"):
        idx = body.rfind("```")
        body = body[:idx]
    return body.strip()


def _coerce_tool_call_obj(
    obj: Any,
    index: int,
    *,
    allowed_names: frozenset[str] | None = None,
    strict: bool = False,
) -> ParsedToolCall | None:
    if not isinstance(obj, dict):
        return None

    name: Any = None
    has_args_key = False
    args: Any = None

    if "function" in obj and isinstance(obj["function"], dict):
        if strict and not (set(obj.keys()) <= _STRICT_OPENAI_KEYS):
            return None
        if strict and obj.get("type") not in (None, "function"):
            return None
        fn = obj["function"]
        if strict and not (set(fn.keys()) <= _STRICT_TOOL_KEYS):
            return None
        name = fn.get("name")
        for key in ("arguments", "parameters"):
            if key in fn:
                has_args_key = True
                args = fn[key]
                break
    elif "name" in obj:
        if strict and not (set(obj.keys()) <= _STRICT_TOOL_KEYS):
            return None
        name = obj.get("name")
        for key in ("arguments", "parameters"):
            if key in obj:
                has_args_key = True
                args = obj[key]
                break
    elif "tool" in obj:
        if strict and not (set(obj.keys()) <= _STRICT_ALT_KEYS):
            return None
        name = obj.get("tool")
        for key in ("args", "arguments", "parameters"):
            if key in obj:
                has_args_key = True
                args = obj[key]
                break
    else:
        return None

    if not isinstance(name, str) or not name.strip():
        return None
    clean_name = name.strip()

    if strict:
        if not has_args_key:
            return None
        if allowed_names and clean_name not in allowed_names:
            return None
        if not isinstance(args, (dict, str)):
            return None
        if isinstance(args, str):
            try:
                parsed_args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                return None
            if not isinstance(parsed_args, dict):
                return None

    if args is None:
        args = {}
    if isinstance(args, str):
        args_str = args
    else:
        args_str = json.dumps(args, ensure_ascii=False)
    return ParsedToolCall(index=index, id=_new_call_id(), name=clean_name, arguments=args_str)


def _longest_tag_prefix_suffix(text: str, tags: Sequence[str]) -> int:
    """Return length of longest suffix of `text` that is a proper prefix of any tag."""
    best = 0
    for tag in tags:
        max_k = min(len(text), len(tag) - 1)
        for k in range(max_k, best, -1):
            if text.endswith(tag[:k]):
                best = k
                break
    return best


class ToolCallStreamParser:
    """Incrementally separates assistant prose from structured tool calls during streaming.

    Supports:
    - `<tool_call>...</tool_call>`, `<tool_calls>...</tool_calls>`, `<function_call>...</function_call>`
    - Mistral `[TOOL_CALLS] [...]` / `{...}`
    - Llama-3 `<|python_tag|> {...}`
    - Fenced ```` ```tool_call ... ``` ```` blocks (always) and ```` ```json ... ``` ```` / bare JSON
      tool-call objects when `allowed_names` are supplied (preventing false positives on prose JSON)

    Also respects `<think>...</think>` reasoning blocks (e.g. Qwen3) so mentions of
    `<tool_call>` or JSON inside chain-of-thought reasoning are emitted as prose rather than
    parsed as executable tool calls.
    """

    _XML_PAIRS = (
        ("<tool_call>", "</tool_call>"),
        ("<tool_calls>", "</tool_calls>"),
        ("<function_call>", "</function_call>"),
    )
    _OPEN_TAGS = (
        "<tool_call>",
        "<tool_calls>",
        "<function_call>",
        "[TOOL_CALLS]",
        "<|python_tag|>",
        "<think>",
        "```",
    )
    _THINK_OPEN = "<think>"
    _THINK_CLOSE = "</think>"

    def __init__(
        self,
        enabled: bool = True,
        max_call_bytes: int = 256 * 1024,
        allowed_names: Sequence[str] | None = None,
    ) -> None:
        self.enabled = enabled
        self.max_call_bytes = max(1024, int(max_call_bytes))
        cleaned = {n.strip() for n in (allowed_names or ()) if isinstance(n, str) and n.strip()}
        self._allowed_names: frozenset[str] | None = frozenset(cleaned) if cleaned else None
        self._buf: str = ""
        # States: "text" | "think" | "xml_call" | "mistral_calls" | "fence" | "passthrough_fence" | "bare_json"
        self._state: str = "text"
        self._active_open: str = ""
        self._active_close: str = ""
        self._next_index: int = 0
        self._at_line_start: bool = True
        self.tool_calls: list[ParsedToolCall] = []

    def _emit_text(self, target: list[str], text: str) -> None:
        if not text:
            return
        target.append(text)
        self._at_line_start = text.endswith("\n")

    @staticmethod
    def _find_closing_fence(text: str, start: int) -> tuple[int, int] | None:
        """Find a line-anchored closing ```` ``` ```` fence starting at or after `start`.

        Returns `(fence_start_idx, fence_end_idx)` where `fence_end_idx` is right after the
        three backticks, or `None` if no closing fence is present yet.
        """
        n = len(text)
        pos = start
        while pos < n:
            line_end = text.find("\n", pos)
            seg_end = n if line_end < 0 else line_end
            idx = pos
            while idx < seg_end and text[idx] in (" ", "\t"):
                idx += 1
            if text.startswith("```", idx):
                after = idx + 3
                rest = text[after:seg_end]
                if not rest or rest.strip(" \t\r") == "":
                    # Only finalize at EOF if there's already a newline, or full triple backticks
                    # wait — at EOF without newline, wait for more chars only if trailing whitespace?
                    # Safe: if line_end >= 0, definitely closed; at EOF return match cleanly.
                    return idx, after
            if line_end < 0:
                break
            pos = line_end + 1
        return None

    def _find_bare_json_start(self, text: str) -> int:
        if not self._allowed_names:
            return -1
        line_start = self._at_line_start
        for idx, ch in enumerate(text):
            if ch == "\n":
                line_start = True
                continue
            if ch in (" ", "\t", "\r"):
                continue
            if ch == "{" and line_start:
                return idx
            line_start = False
        return -1

    def feed(self, chunk: str) -> tuple[str, list[ParsedToolCall]]:
        """Consume a streamed text delta; return `(safe_text_delta, completed_tool_calls)`."""
        if not chunk:
            return "", []
        if not self.enabled:
            return chunk, []

        self._buf += chunk
        emitted_text: list[str] = []
        emitted_calls: list[ParsedToolCall] = []

        while self._buf:
            if self._state == "text":
                matches: list[tuple[int, str, str]] = []
                for open_tag, close_tag in self._XML_PAIRS:
                    pos = self._buf.find(open_tag)
                    if pos >= 0:
                        matches.append((pos, open_tag, close_tag))
                for open_tag in ("[TOOL_CALLS]", "<|python_tag|>", self._THINK_OPEN, "```"):
                    pos = self._buf.find(open_tag)
                    if pos >= 0:
                        matches.append((pos, open_tag, ""))
                bare_pos = self._find_bare_json_start(self._buf)
                if bare_pos >= 0:
                    matches.append((bare_pos, "{", ""))

                if matches:
                    # Prefer earliest position; break ties by longest tag so `<tool_calls>` wins over `<tool_call>`
                    pos, tag, close_tag = min(matches, key=lambda x: (x[0], -len(x[1])))
                    if pos > 0:
                        self._emit_text(emitted_text, self._buf[:pos])
                    if tag == "{":
                        self._state = "bare_json"
                        continue
                    self._buf = self._buf[pos + len(tag) :]
                    if tag == self._THINK_OPEN:
                        self._emit_text(emitted_text, self._THINK_OPEN)
                        self._state = "think"
                    elif close_tag:
                        self._active_open = tag
                        self._active_close = close_tag
                        self._state = "xml_call"
                    elif tag in ("[TOOL_CALLS]", "<|python_tag|>"):
                        self._active_open = tag
                        self._state = "mistral_calls"
                    else:  # "```"
                        self._state = "fence"
                    continue

                hold = _longest_tag_prefix_suffix(self._buf, self._OPEN_TAGS)
                safe_len = len(self._buf) - hold
                if safe_len > 0:
                    self._emit_text(emitted_text, self._buf[:safe_len])
                    self._buf = self._buf[safe_len:]
                break

            elif self._state == "think":
                close_pos = self._buf.find(self._THINK_CLOSE)
                if close_pos >= 0:
                    end = close_pos + len(self._THINK_CLOSE)
                    self._emit_text(emitted_text, self._buf[:end])
                    self._buf = self._buf[end:]
                    self._state = "text"
                    continue

                hold = _longest_tag_prefix_suffix(self._buf, (self._THINK_CLOSE,))
                safe_len = len(self._buf) - hold
                if safe_len > 0:
                    self._emit_text(emitted_text, self._buf[:safe_len])
                    self._buf = self._buf[safe_len:]
                break

            elif self._state == "xml_call":
                close_pos = self._buf.find(self._active_close)
                if close_pos < 0:
                    if len(self._buf) > self.max_call_bytes:
                        self._emit_text(emitted_text, self._active_open + self._buf)
                        self._buf = ""
                        self._state = "text"
                    break
                raw_block = self._buf[:close_pos].strip()
                self._buf = self._buf[close_pos + len(self._active_close) :]
                if self._buf.startswith("\n"):
                    self._buf = self._buf[1:]
                    self._at_line_start = True
                self._state = "text"

                parsed = self._parse_json_calls(_strip_optional_fence(raw_block), strict=False)
                if parsed:
                    emitted_calls.extend(parsed)
                else:
                    self._emit_text(emitted_text, f"{self._active_open}{raw_block}{self._active_close}")

            elif self._state == "mistral_calls":
                stripped = self._buf.lstrip()
                if not stripped:
                    break
                if stripped[0] in ("[", "{"):
                    try:
                        obj, end_idx = json.JSONDecoder().raw_decode(stripped)
                    except json.JSONDecodeError:
                        if len(self._buf) > self.max_call_bytes:
                            self._emit_text(emitted_text, self._active_open + self._buf)
                            self._buf = ""
                            self._state = "text"
                        break
                    lead_ws = len(self._buf) - len(stripped)
                    self._buf = self._buf[lead_ws + end_idx :]
                    if self._buf.startswith("\n"):
                        self._buf = self._buf[1:]
                        self._at_line_start = True
                    self._state = "text"
                    calls = self._coerce_many(obj, strict=False)
                    if calls:
                        emitted_calls.extend(calls)
                    else:
                        self._emit_text(emitted_text, f"{self._active_open} {stripped[:end_idx]}")
                    continue
                if stripped.startswith("```"):
                    self._buf = stripped[3:]
                    self._state = "fence"
                    continue
                # Unexpected non-JSON token after [TOOL_CALLS] / <|python_tag|>: return to text safely
                self._emit_text(emitted_text, self._active_open + self._buf)
                self._buf = ""
                self._state = "text"
                break

            elif self._state == "fence":
                nl_pos = self._buf.find("\n")
                if nl_pos < 0:
                    if len(self._buf) > 64:
                        self._emit_text(emitted_text, "```" + self._buf)
                        self._buf = ""
                        self._state = "text"
                    break
                lang = self._buf[:nl_pos].strip().lower()
                is_tool_fence = lang in ("tool_call", "tool_calls", "function_call", "tool_code")
                is_xml_fence = lang == "xml"
                is_json_fence = lang in ("json", "jsonc", "")
                if not is_tool_fence and not is_xml_fence and not (is_json_fence and self._allowed_names):
                    self._emit_text(emitted_text, "```" + self._buf[: nl_pos + 1])
                    self._buf = self._buf[nl_pos + 1 :]
                    self._state = "passthrough_fence"
                    continue
                close_match = self._find_closing_fence(self._buf, nl_pos + 1)
                if close_match is None:
                    if len(self._buf) > self.max_call_bytes:
                        self._emit_text(emitted_text, "```" + self._buf)
                        self._buf = ""
                        self._state = "text"
                    break
                close_pos, close_end = close_match
                inner = self._buf[nl_pos + 1 : close_pos].strip()
                raw_full = "```" + self._buf[:close_end]
                self._buf = self._buf[close_end:]
                if self._buf.startswith("\n"):
                    self._buf = self._buf[1:]
                    self._at_line_start = True
                self._state = "text"

                if is_xml_fence or any(inner.startswith(open_tag) for open_tag, _ in self._XML_PAIRS):
                    sub_calls = self._parse_xml_tool_calls(inner)
                    if sub_calls:
                        emitted_calls.extend(sub_calls)
                    else:
                        self._emit_text(emitted_text, raw_full)
                else:
                    parsed = self._parse_json_calls(inner, strict=not is_tool_fence)
                    if parsed:
                        emitted_calls.extend(parsed)
                    else:
                        self._emit_text(emitted_text, raw_full)

            elif self._state == "passthrough_fence":
                close_match = self._find_closing_fence(self._buf, 0)
                if close_match is not None:
                    _, close_end = close_match
                    # Emit closing fence line and return to normal text parsing
                    if close_end < len(self._buf) and self._buf[close_end] == "\n":
                        close_end += 1
                    self._emit_text(emitted_text, self._buf[:close_end])
                    self._buf = self._buf[close_end:]
                    self._state = "text"
                    continue
                # Stream completed lines eagerly so code examples don't buffer in memory
                last_nl = self._buf.rfind("\n")
                if last_nl >= 0:
                    self._emit_text(emitted_text, self._buf[: last_nl + 1])
                    self._buf = self._buf[last_nl + 1 :]
                break

            elif self._state == "bare_json":
                # Quick bail-out if text after '{' cannot be a JSON object key
                after = self._buf[1:].lstrip()
                if not after:
                    break
                if after[0] not in ('"', "}"):
                    self._emit_text(emitted_text, self._buf[0])
                    self._buf = self._buf[1:]
                    self._state = "text"
                    continue
                if len(self._buf) > self.max_call_bytes:
                    self._emit_text(emitted_text, self._buf[0])
                    self._buf = self._buf[1:]
                    self._state = "text"
                    continue

                # Track string-aware brace depth so incomplete streamed JSON isn't flushed early
                depth = 0
                in_str = False
                escaped = False
                end_idx = -1
                for i, ch in enumerate(self._buf):
                    if in_str:
                        if escaped:
                            escaped = False
                        elif ch == "\\":
                            escaped = True
                        elif ch == '"':
                            in_str = False
                    else:
                        if ch == '"':
                            in_str = True
                        elif ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth == 0:
                                end_idx = i + 1
                                break
                if end_idx < 0:
                    break

                raw_obj = self._buf[:end_idx]
                self._buf = self._buf[end_idx:]
                self._state = "text"
                calls = self._parse_json_calls(raw_obj, strict=True)
                if calls:
                    if self._buf.startswith("\n"):
                        self._buf = self._buf[1:]
                        self._at_line_start = True
                    emitted_calls.extend(calls)
                else:
                    self._emit_text(emitted_text, raw_obj)

        return "".join(emitted_text), emitted_calls

    def finalize(self) -> tuple[str, list[ParsedToolCall]]:
        """Flush any buffered remainder at end-of-generation."""
        if not self.enabled or not self._buf:
            return "", []

        rem = self._buf
        self._buf = ""
        state = self._state
        self._state = "text"

        if state in ("xml_call", "mistral_calls"):
            parsed = self._parse_json_calls(_strip_optional_fence(rem.strip()), strict=False)
            if parsed:
                return "", parsed
            return rem, []

        if state == "fence":
            nl_pos = rem.find("\n")
            if nl_pos >= 0:
                lang = rem[:nl_pos].strip().lower()
                is_tool_fence = lang in ("tool_call", "tool_calls", "function_call", "tool_code")
                is_xml_fence = lang == "xml"
                inner = rem[nl_pos + 1 :].strip()
                if inner.endswith("```"):
                    inner = inner[:-3].strip()
                if is_xml_fence or any(inner.startswith(open_tag) for open_tag, _ in self._XML_PAIRS):
                    sub_calls = self._parse_xml_tool_calls(inner)
                    if sub_calls:
                        return "", sub_calls
                else:
                    parsed = self._parse_json_calls(inner, strict=not is_tool_fence)
                    if parsed:
                        return "", parsed
            return "```" + rem, []

        if state == "bare_json":
            parsed = self._parse_json_calls(rem.strip(), strict=True)
            if parsed:
                return "", parsed
            return rem, []

        return rem, []

    def _parse_xml_tool_calls(self, raw: str) -> list[ParsedToolCall]:
        """Parse one or more `<tool_call>` / `<tool_calls>` / `<function_call>` blocks inside a fence."""
        pos = 0
        n = len(raw)
        collected: list[ParsedToolCall] = []
        saved_index = self._next_index
        saved_len = len(self.tool_calls)
        while pos < n:
            while pos < n and raw[pos] in " \t\r\n":
                pos += 1
            if pos >= n:
                break
            matched_pair = None
            for open_tag, close_tag in self._XML_PAIRS:
                if raw.startswith(open_tag, pos):
                    matched_pair = (open_tag, close_tag)
                    break
            if matched_pair is None:
                # Non-tool XML mixed in: rollback so original fence is preserved verbatim
                self._next_index = saved_index
                del self.tool_calls[saved_len:]
                return []
            open_tag, close_tag = matched_pair
            close_pos = raw.find(close_tag, pos + len(open_tag))
            if close_pos < 0:
                self._next_index = saved_index
                del self.tool_calls[saved_len:]
                return []
            inner_json = _strip_optional_fence(raw[pos + len(open_tag) : close_pos].strip())
            parsed = self._parse_json_calls(inner_json, strict=False)
            if not parsed:
                self._next_index = saved_index
                del self.tool_calls[saved_len:]
                return []
            collected.extend(parsed)
            pos = close_pos + len(close_tag)
        return collected

    def _coerce_many(self, obj: Any, *, strict: bool = False) -> list[ParsedToolCall]:
        items = obj if isinstance(obj, list) else [obj]
        out: list[ParsedToolCall] = []
        for item in items:
            tc = _coerce_tool_call_obj(
                item,
                self._next_index,
                allowed_names=self._allowed_names,
                strict=strict,
            )
            if tc is not None:
                self._next_index += 1
                self.tool_calls.append(tc)
                out.append(tc)
        return out

    def _parse_json_calls(self, raw: str, *, strict: bool = False) -> list[ParsedToolCall]:
        if not raw:
            return []
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return []
        return self._coerce_many(obj, strict=strict)
