"""Client for the configured model gateway's JSON chat-completions interface."""

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

if __package__:
    from .scene_io import reject_json_constant, unique_object
else:
    from scene_io import reject_json_constant, unique_object

MAX_RESPONSE_BYTES = 1_048_576
DEFAULT_MAX_OUTPUT_TOKENS = 512
LAST_USAGE: dict[str, int] = {}
LAST_FINISH_REASON: str | None = None
LAST_RAW_CONTENT = ""


class ModelError(RuntimeError):
    """The gateway is unavailable or returned an unusable response."""

    def __init__(self, message: str, *, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


def retry_delay(value: str | None) -> float:
    if value is not None:
        try:
            seconds = float(value)
        except ValueError:
            try:
                timestamp = parsedate_to_datetime(value)
                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=timezone.utc)
                seconds = (timestamp - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                return 0.25
        # Treat a large positive delay as outside the budget instead of capping it.
        if not math.isnan(seconds):
            return max(0.0, seconds)
    return 0.25


class RejectRedirects(HTTPRedirectHandler):
    """Keep the authorization header on the configured gateway."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = None  # ★ v42: 进程级缓存 opener — ssl 上下文 + CA 证书链只加载一次


def _get_opener():
    """★ v42 性能: build_opener 每请求重建会重复加载系统 CA 证书 (30-50ms CPU 且持 GIL,
    拖慢等待 LLM 的主线程 numpy 循环)。缓存 opener + 预建 ssl 上下文, 一次构建全场复用。"""
    global _OPENER
    if _OPENER is None:
        try:
            import ssl as _ssl
            from urllib.request import HTTPSHandler
            _ctx = _ssl.create_default_context()
            _OPENER = build_opener(RejectRedirects(), HTTPSHandler(context=_ctx))
        except Exception:
            _OPENER = build_opener(RejectRedirects())
    return _OPENER


def parse_json(payload):
    return json.loads(payload, parse_constant=reject_json_constant, object_pairs_hook=unique_object)


def extract_json_object(content: str) -> dict:
    """Parse a JSON object even when the model wraps it in prose or a code fence."""
    text = content.strip()
    fence = chr(96) * 3
    if text.startswith(fence):
        text = text[len(fence):]
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.lstrip("\r\n")
        if text.rstrip().endswith(fence):
            text = text.rstrip()[:-len(fence)]
        text = text.strip()

    candidates = [text]
    for start, char in enumerate(text):
        if char != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            current = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
            elif current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:index + 1])
                    break
        if len(candidates) > 20:
            break

    for candidate in candidates:
        try:
            value = parse_json(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict):
            return value
    raise ModelError("The model message is not a JSON object.")


@dataclass(frozen=True)
class ModelClient:
    endpoint: str
    model: str
    api_key: str = field(repr=False)
    use_json_schema: bool = False
    timeout: float = 120.0

    @classmethod
    def from_env(cls):
        names = ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY")
        values = {name: os.environ.get(name, "").strip() for name in names}
        missing = [name for name in names if not values[name]]
        if missing:
            raise ModelError(f"Missing model configuration: {', '.join(missing)}.")
        base_url = values["LLM_BASE_URL"].rstrip("/")
        try:
            parsed = urlsplit(base_url)
            if (
                parsed.scheme not in ("http", "https") or not parsed.hostname
                or parsed.username is not None or parsed.query or parsed.fragment
            ):
                raise ValueError
            _ = parsed.port
        except ValueError:
            raise ModelError("LLM_BASE_URL must be an HTTP(S) gateway base URL.") from None
        try:
            timeout = float(os.environ.get("LLM_TIMEOUT_SECONDS", "120"))
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError
        except ValueError:
            raise ModelError("LLM_TIMEOUT_SECONDS must be positive and finite.") from None
        return cls(
            endpoint=f"{base_url}/chat/completions",
            model=values["LLM_MODEL"],
            api_key=values["LLM_API_KEY"],
            use_json_schema=os.environ.get("LLM_USE_JSON_SCHEMA") == "1",
            timeout=timeout,
        )

    def complete(
        self, stage: str, instructions: str, data: dict, schema: dict,
        *, budget: float | None = None, max_tokens_override: int | None = None,
    ) -> dict:
        """Send one request and decode the assistant's JSON object."""
        global LAST_FINISH_REASON, LAST_RAW_CONTENT
        try:
            max_tokens = int(os.environ.get("LLM_MAX_OUTPUT_TOKENS", str(DEFAULT_MAX_OUTPUT_TOKENS)))
        except ValueError:
            raise ModelError("LLM_MAX_OUTPUT_TOKENS must be a positive integer.") from None
        if max_tokens_override is not None:
            # v51 batch 模式: 一次输出全部 scene 的 gating (~1800 tokens, reasoning 精简 20 字符),
            # 默认 512 会截断 (纪律1)
            max_tokens = int(max_tokens_override)
        if max_tokens <= 0:
            raise ModelError("LLM_MAX_OUTPUT_TOKENS must be a positive integer.")
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": f"{instructions}\nReturn only JSON matching this schema: "
                    + json.dumps(schema, ensure_ascii=False),
                },
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
        }
        thinking = os.environ.get("LLM_ENABLE_THINKING")
        if thinking is not None:
            payload["enable_thinking"] = thinking.strip().lower() in ("1", "true", "yes", "on")
        if self.use_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": stage, "strict": True, "schema": schema},
            }
        request = Request(
            self.endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        timeout = self.timeout if budget is None else min(self.timeout, budget)
        if timeout <= 0:
            raise ModelError("Model-call time budget exhausted.")
        deadline = monotonic() + timeout
        raw = bytearray()
        try:
            with _get_opener().open(request, timeout=timeout) as response:
                while True:
                    chunk = response.read1(16_384)
                    if monotonic() >= deadline:
                        raise TimeoutError
                    if not chunk:
                        break
                    raw.extend(chunk)
                    if len(raw) > MAX_RESPONSE_BYTES:
                        raise ModelError("Model gateway response exceeded the size limit.")
            envelope = parse_json(raw)
        except HTTPError as exc:
            delay = retry_delay(exc.headers.get("Retry-After")) if exc.code in (429, 502, 503, 504) else None
            exc.close()
            raise ModelError(f"Model gateway returned HTTP {exc.code}.", retry_after=delay) from None
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ModelError("Model gateway request timed out.") from None
            raise ModelError("Could not complete the model gateway request.") from None
        except TimeoutError:
            raise ModelError("Model gateway request timed out.") from None
        except (OSError, HTTPException):
            raise ModelError("Could not complete the model gateway request.") from None
        except (ValueError, RecursionError):
            raise ModelError("Model gateway response is not valid JSON.") from None

        usage = envelope.get("usage") if isinstance(envelope, dict) else None
        LAST_USAGE.clear()
        if isinstance(usage, dict):
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if type(usage.get(key)) is int and usage[key] >= 0:
                    LAST_USAGE[key] = usage[key]
        try:
            choice = envelope["choices"][0]
            LAST_FINISH_REASON = choice.get("finish_reason")
            content = choice["message"]["content"]
        except (TypeError, KeyError, IndexError):
            raise ModelError("Model gateway response is missing message content.") from None
        if not isinstance(content, str) or not content.strip():
            raise ModelError("Model gateway returned empty message content.")

        global LAST_RAW_CONTENT
        LAST_RAW_CONTENT = content[:4000]
        return extract_json_object(content)
