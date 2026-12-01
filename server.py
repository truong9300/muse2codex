#!/usr/bin/env python3
"""muse2codex — proxy Muse (muse2api) into a Codex-compatible API.

Exposes, backed by a muse2api server:
  GET  /                  health / hello
  GET  /v1/models         model list (proxied, with static fallback)
  POST /v1/chat/completions   OpenAI chat completions, incl. tools
  POST /v1/responses          Codex Responses API, incl. tools

muse2api itself has no Responses API and no tool calling, so tools are
emulated the way aurorax-neo/chat2api does it: the tool schemas are
injected as a system prompt, the model is asked to answer with a single
JSON tool-call block when a tool is needed, and that block is parsed
back into OpenAI `tool_calls` / Responses `function_call` items.

Stdlib only — no dependencies.

Config (env vars):
  PORT                listen port (Render sets this; default 8000)
  API_KEY             local key clients send: Authorization: Bearer <key>
                      default: sk-muse2codex-test (test key only)
  MUSE2API_BASE_URL   muse2api base, default http://100.117.102.5:18610/v1
                      (Tailscale — reachable from the VPS / tailnet only.
                      For Render, point this at a public muse2api URL,
                      e.g. a Cloudflare Tunnel URL.)
  MUSE2API_KEY        muse2api key (required, never commit this)
  MUSE2API_PROXY      optional http proxy URL for upstream calls
                      (e.g. a Tailscale tunnel proxy)
  MUSE2API_TIMEOUT    upstream timeout seconds (default 300)
"""
import json
import os
import re
import time
import uuid
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("PORT", "8000"))
API_KEY = os.environ.get("API_KEY", "sk-muse2codex-test").strip()
MUSE2API_BASE_URL = os.environ.get(
    "MUSE2API_BASE_URL", "http://100.117.102.5:18610/v1"
).strip().rstrip("/")
MUSE2API_KEY = os.environ.get("MUSE2API_KEY", "").strip()
MUSE2API_PROXY = os.environ.get("MUSE2API_PROXY", "").strip()
TIMEOUT = int(os.environ.get("MUSE2API_TIMEOUT", "300"))

KNOWN_MODELS = ["muse-spark", "muse-image", "muse-video"]


def map_model(model):
    """Map a requested model name to a real muse2api model."""
    if not model:
        return "muse-spark"
    m = str(model).strip()
    if m in KNOWN_MODELS:
        return m
    # Codex / OpenAI style names -> Muse chat model
    return "muse-spark"


def upstream_headers():
    return {
        "Authorization": "Bearer " + MUSE2API_KEY,
        "Content-Type": "application/json",
    }


def upstream_call(path, payload):
    """POST JSON to muse2api, return parsed JSON. Raises on failure."""
    url = MUSE2API_BASE_URL + path
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=upstream_headers(), method="POST")
    if MUSE2API_PROXY:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": MUSE2API_PROXY, "https": MUSE2API_PROXY})
        )
    else:
        opener = urllib.request.build_opener()
    with opener.open(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upstream_get(path):
    url = MUSE2API_BASE_URL + path
    req = urllib.request.Request(url, headers=upstream_headers(), method="GET")
    if MUSE2API_PROXY:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": MUSE2API_PROXY, "https": MUSE2API_PROXY})
        )
    else:
        opener = urllib.request.build_opener()
    with opener.open(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------- tools

def tool_system_prompt(tools, forced_name=None):
    schemas = []
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        schemas.append(
            {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    lines = [
        "You have access to these tools (as JSON):",
        json.dumps(schemas, ensure_ascii=False),
    ]
    if forced_name:
        lines.append(
            "You MUST call the tool named '%s'. Reply with ONLY this JSON, "
            "nothing else: {\"tool_calls\": [{\"name\": \"%s\", \"arguments\": {}}]} "
            "with arguments filled from the user request." % (forced_name, forced_name)
        )
    else:
        lines.append(
            "If the user request needs one of these tools, reply with ONLY this "
            "JSON and nothing else: "
            "{\"tool_calls\": [{\"name\": \"<tool name>\", \"arguments\": {<args>}}]}. "
            "If no tool is needed, reply normally in plain text."
        )
    return "\n".join(lines)


def parse_tool_calls(text):
    """Extract tool_calls from model text. Returns list or None."""
    if not text:
        return None
    # fenced json block first
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = []
    if m:
        candidates.append(m.group(1))
    # any {...} block containing tool_calls / name+arguments
    for m in re.finditer(r"\{[^{}]*\"tool_calls\"[^{}]*\}", text, re.S):
        candidates.append(m.group(0))
    candidates.append(text.strip())
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool_calls"), list):
            out = []
            for tc in obj["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                name = tc.get("name") or (tc.get("function") or {}).get("name")
                args = tc.get("arguments")
                if isinstance(args, dict):
                    args = json.dumps(args, ensure_ascii=False)
                elif args is None:
                    args = (tc.get("function") or {}).get("arguments", "{}")
                if name:
                    out.append({"name": name, "arguments": args or "{}"})
            if out:
                return out
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", {})
            if isinstance(args, dict):
                args = json.dumps(args, ensure_ascii=False)
            return [{"name": obj["name"], "arguments": args or "{}"}]
    return None


def to_chat_messages(messages):
    """Normalise OpenAI/Responses messages for muse2api chat completions."""
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict):
                    parts.append(p.get("text", "") or p.get("content", ""))
                else:
                    parts.append(str(p))
            content = "".join(parts)
        if role == "tool":
            name = m.get("name") or m.get("tool_call_id") or "tool"
            out.append(
                {"role": "user", "content": "Tool result for %s: %s" % (name, content)}
            )
        elif role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                calls.append("%s(%s)" % (fn.get("name", ""), fn.get("arguments", "")))
            out.append(
                {"role": "assistant", "content": "Called tool(s): " + "; ".join(calls)}
            )
        else:
            out.append({"role": role, "content": str(content)})
    return out


def call_muse(messages, model, tools=None, forced_tool=None):
    """Call muse2api chat completions. Returns (text, tool_calls_or_None)."""
    msgs = to_chat_messages(messages)
    if tools:
        # tools go in as a system prompt (emulation, see module docstring)
        msgs = [{"role": "system", "content": tool_system_prompt(tools, forced_tool)}] + msgs
    payload = {
        "model": map_model(model),
        "messages": msgs,
        "stream": False,
    }
    resp = upstream_call("/chat/completions", payload)
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    if isinstance(text, list):  # defensive: content parts
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    # muse2api may return native tool_calls already — pass them through
    native = msg.get("tool_calls")
    if native:
        out = []
        for tc in native:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            out.append(
                {
                    "name": fn.get("name", ""),
                    "arguments": fn.get("arguments", "{}"),
                }
            )
        return text, out or None
    if tools:
        return text, parse_tool_calls(text)
    return text, None


def openai_tool_calls(tool_calls):
    out = []
    for tc in tool_calls:
        out.append(
            {
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {"name": tc["name"], "arguments": tc["arguments"]},
            }
        )
    return out


# ---------------------------------------------------------------- handler

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep logs quiet but useful
        print("%s %s" % (self.command, self.path), flush=True)

    # -- helpers
    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, code, text, ctype="text/plain"):
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            return json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            return {}

    def _check_auth(self):
        if self.path in ("/", "/healthz"):
            return True
        auth = self.headers.get("Authorization", "")
        token = auth.strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if token != API_KEY:
            self._send_json(
                401,
                {"detail": {"code": 401, "msg": "Incorrect API key provided.", "error": None}},
            )
            return False
        return True

    def _check_upstream_key(self):
        if not MUSE2API_KEY:
            self._send_json(
                502,
                {
                    "detail": {
                        "code": 502,
                        "msg": "upstream request failed",
                        "error": "MUSE2API_KEY is not set on the server",
                    }
                },
            )
            return False
        return True

    # -- routes
    def do_GET(self):
        if self.path in ("/", "/healthz"):
            self._send_text(200, "hello, this is muse2codex.")
            return
        if not self._check_auth():
            return
        if self.path == "/v1/models":
            try:
                data = upstream_get("/v1/models")
                self._send_json(200, data)
            except Exception as e:
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": m, "object": "model", "owned_by": "muse"}
                            for m in KNOWN_MODELS
                        ],
                    },
                )
            return
        self._send_json(404, {"detail": {"code": 404, "msg": "not found", "error": None}})

    def do_POST(self):
        if not self._check_auth():
            return
        if not self._check_upstream_key():
            return
        body = self._read_json()
        try:
            if self.path == "/v1/chat/completions":
                self._handle_chat(body)
            elif self.path == "/v1/responses":
                self._handle_responses(body)
            else:
                self._send_json(404, {"detail": {"code": 404, "msg": "not found", "error": None}})
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read().decode("utf-8"))
            except Exception:
                detail = {"message": str(e)}
            self._send_json(
                502,
                {"detail": {"code": 502, "msg": "upstream request failed", "error": str(detail)[:500]}},
            )
        except Exception as e:
            self._send_json(
                502,
                {"detail": {"code": 502, "msg": "upstream request failed", "error": str(e)[:500]}},
            )

    # -- chat completions
    def _handle_chat(self, body):
        model = body.get("model", "auto")
        messages = body.get("messages", [])
        tools = body.get("tools") or None
        tool_choice = body.get("tool_choice")
        forced = None
        if isinstance(tool_choice, dict) and tool_choice.get("function", {}).get("name"):
            forced = tool_choice["function"]["name"]
        elif tool_choice == "none":
            tools = None
        text, tool_calls = call_muse(messages, model, tools, forced)
        req_model = model if isinstance(model, str) else "auto"
        if body.get("stream"):
            self._send_chat_stream(req_model, text, tool_calls)
            return
        if tool_calls:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": openai_tool_calls(tool_calls),
            }
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": text}
            finish = "stop"
        self._send_json(
            200,
            {
                "id": "chatcmpl-" + uuid.uuid4().hex[:24],
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req_model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
        )

    def _send_chat_stream(self, model, text, tool_calls):
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        def chunk(delta, finish=None):
            return {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        events = []
        if tool_calls:
            events.append(chunk({"role": "assistant", "tool_calls": openai_tool_calls(tool_calls)}))
            events.append(chunk({}, "tool_calls"))
        else:
            events.append(chunk({"role": "assistant", "content": text}))
            events.append(chunk({}, "stop"))
        body = "".join("data: %s\n\n" % json.dumps(e, ensure_ascii=False) for e in events)
        body += "data: [DONE]\n\n"
        self._send_text(200, body, "text/event-stream")

    # -- responses
    def _handle_responses(self, body):
        model = body.get("model", "auto")
        req_model = model if isinstance(model, str) else "auto"
        # normalise input -> chat messages
        raw_input = body.get("input", "")
        messages = []
        if isinstance(raw_input, str):
            if raw_input:
                messages.append({"role": "user", "content": raw_input})
        elif isinstance(raw_input, list):
            for item in raw_input:
                if not isinstance(item, dict):
                    continue
                content = item.get("content", "")
                if isinstance(content, list):
                    content = "".join(
                        p.get("text", "") for p in content if isinstance(p, dict)
                    )
                messages.append({"role": item.get("role", "user"), "content": str(content)})
        # instructions become a system message
        if body.get("instructions"):
            messages = [{"role": "system", "content": body["instructions"]}] + messages
        tools = body.get("tools") or None
        # Responses tools use {"type":"function","name":...,"parameters":...}
        norm_tools = []
        for t in tools or []:
            if isinstance(t, dict) and t.get("type") == "function":
                norm_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": t.get("name", ""),
                            "description": t.get("description", ""),
                            "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                        },
                    }
                )
            elif isinstance(t, dict):
                norm_tools.append(t)
        tools = norm_tools or None
        tool_choice = body.get("tool_choice")
        forced = None
        if isinstance(tool_choice, dict) and tool_choice.get("name"):
            forced = tool_choice["name"]
        elif tool_choice == "none":
            tools = None
        text, tool_calls = call_muse(messages, model, tools, forced)
        resp_id = "resp_" + uuid.uuid4().hex[:24]
        output = []
        if tool_calls:
            for tc in tool_calls:
                output.append(
                    {
                        "type": "function_call",
                        "id": "call_" + uuid.uuid4().hex[:24],
                        "call_id": "call_" + uuid.uuid4().hex[:24],
                        "name": tc["name"],
                        "arguments": tc["arguments"],
                        "status": "completed",
                    }
                )
        else:
            output.append(
                {
                    "type": "message",
                    "id": "msg_" + uuid.uuid4().hex[:24],
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text}],
                }
            )
        resp = {
            "id": resp_id,
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "model": req_model,
            "output": output,
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }
        if body.get("stream"):
            events = []
            events.append({"type": "response.created", "response": resp})
            if tool_calls:
                for item in output:
                    events.append({"type": "response.output_item.added", "item": item})
            else:
                events.append(
                    {"type": "response.output_text.delta", "item_id": output[0]["id"], "delta": text}
                )
                events.append(
                    {"type": "response.output_text.done", "item_id": output[0]["id"], "text": text}
                )
            events.append({"type": "response.completed", "response": resp})
            body_text = "".join(
                "data: %s\n\n" % json.dumps(e, ensure_ascii=False) for e in events
            )
            self._send_text(200, body_text, "text/event-stream")
            return
        self._send_json(200, resp)


if __name__ == "__main__":
    print(
        "muse2codex listening on 0.0.0.0:%d upstream=%s"
        % (PORT, MUSE2API_BASE_URL),
        flush=True,
    )
    if not MUSE2API_KEY:
        print("WARNING: MUSE2API_KEY is not set — /v1/* will return 502.", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
