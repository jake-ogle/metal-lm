"""Tool-calling prompt formatting and incremental streaming parser for ChatML, Llama-3, and Mistral."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any, Sequence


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
        "</tool_call>"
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
    tpl = (chat_template or "raw").lower()

    if tpl == "chatml":
        return _format_chatml(messages, active_tools, tool_choice, add_generation_prompt)
    if tpl == "llama3":
        return _format_llama3(messages, active_tools, tool_choice, add_generation_prompt)
    if tpl == "mistral":
        return _format_mistral(messages, active_tools, add_generation_prompt)
    return _format_raw(messages, active_tools, tool_choice)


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
        sys_text = "\n\n".join(sys_parts) if sys_parts else "You are a helpful assistant."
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
        sys_text = "\n\n".join(sys_parts) if sys_parts else "You are a helpful assistant."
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


def _coerce_tool_call_obj(obj: Any, index: int) -> ParsedToolCall | None:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    args = obj.get("arguments")
    if args is None:
        args = obj.get("parameters", {})
    if isinstance(args, str):
        args_str = args
    else:
        args_str = json.dumps(args, ensure_ascii=False)
    return ParsedToolCall(index=index, id=_new_call_id(), name=name.strip(), arguments=args_str)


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
    """Incrementally separates assistant prose from `<tool_call>...</tool_call>` and
    Mistral `[TOOL_CALLS] [...]` blocks during token streaming without leaking raw XML tags.
    """

    _OPEN_TAGS = ("<tool_call>", "[TOOL_CALLS]")
    _CLOSE_TAG = "</tool_call>"

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._buf: str = ""
        self._state: str = "text"  # "text" | "xml_call" | "mistral_calls"
        self._next_index: int = 0
        self.tool_calls: list[ParsedToolCall] = []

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
                idx_xml = self._buf.find("<tool_call>")
                idx_mis = self._buf.find("[TOOL_CALLS]")
                matches = [(i, tag) for i, tag in ((idx_xml, "<tool_call>"), (idx_mis, "[TOOL_CALLS]")) if i >= 0]

                if matches:
                    pos, tag = min(matches, key=lambda x: x[0])
                    if pos > 0:
                        emitted_text.append(self._buf[:pos])
                    self._buf = self._buf[pos + len(tag) :]
                    self._state = "xml_call" if tag == "<tool_call>" else "mistral_calls"
                    continue

                hold = _longest_tag_prefix_suffix(self._buf, self._OPEN_TAGS)
                safe_len = len(self._buf) - hold
                if safe_len > 0:
                    emitted_text.append(self._buf[:safe_len])
                    self._buf = self._buf[safe_len:]
                break

            elif self._state == "xml_call":
                close_pos = self._buf.find(self._CLOSE_TAG)
                if close_pos < 0:
                    break
                raw_block = self._buf[:close_pos].strip()
                self._buf = self._buf[close_pos + len(self._CLOSE_TAG) :]
                # Strip single leading newline after </tool_call> so prose stays clean
                if self._buf.startswith("\n"):
                    self._buf = self._buf[1:]
                self._state = "text"

                parsed = self._parse_json_calls(raw_block)
                if parsed:
                    emitted_calls.extend(parsed)
                else:
                    # Malformed JSON inside <tool_call>; fall back to surfacing text rather than dropping silently
                    emitted_text.append(f"<tool_call>{raw_block}</tool_call>")

            elif self._state == "mistral_calls":
                # Mistral emits a JSON array `[...]` until end of message (or next blank line)
                stripped = self._buf.lstrip()
                if stripped.startswith("["):
                    try:
                        obj, end_idx = json.JSONDecoder().raw_decode(stripped)
                    except json.JSONDecodeError:
                        break
                    lead_ws = len(self._buf) - len(stripped)
                    self._buf = self._buf[lead_ws + end_idx :]
                    self._state = "text"
                    calls = self._coerce_many(obj)
                    if calls:
                        emitted_calls.extend(calls)
                    continue
                break

        return "".join(emitted_text), emitted_calls

    def finalize(self) -> tuple[str, list[ParsedToolCall]]:
        """Flush any buffered remainder at end-of-generation."""
        if not self.enabled or not self._buf:
            return "", []

        rem = self._buf
        self._buf = ""
        if self._state in ("xml_call", "mistral_calls"):
            self._state = "text"
            parsed = self._parse_json_calls(rem.strip())
            if parsed:
                return "", parsed
            return rem, []

        return rem, []

    def _coerce_many(self, obj: Any) -> list[ParsedToolCall]:
        items = obj if isinstance(obj, list) else [obj]
        out: list[ParsedToolCall] = []
        for item in items:
            tc = _coerce_tool_call_obj(item, self._next_index)
            if tc is not None:
                self._next_index += 1
                self.tool_calls.append(tc)
                out.append(tc)
        return out

    def _parse_json_calls(self, raw: str) -> list[ParsedToolCall]:
        if not raw:
            return []
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return []
        return self._coerce_many(obj)
