"""Pure-stdlib wrapper around the local Antigravity CLI (`agy`)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import urllib.error
import urllib.request
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

DEFAULT_MODEL = "gemini-4-neon-high"
DEFAULT_TIMEOUT_GRACE_SECONDS = 5.0

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CODE_FENCE_RE = re.compile(
    r"^```(?:[a-zA-Z0-9_-]+(?=[ \t]*\r?\n|[ \t]+))?[ \t]*\r?\n?(.*)\r?\n?```$",
    flags=re.DOTALL,
)
_SPINNER_PREFIX_CHARS = set("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏|/-\\*•")
_MODEL_ID_RE = re.compile(r"^[a-z][a-z0-9._/-]*(?::[a-z0-9._-]+)?$")
_COLUMN_GAP_RE = re.compile(r"\t| {2,}")
_LINE_SPLIT_RE = re.compile(r"\r?\n")
_USAGE_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "thinking_tokens",
    "cache_read_tokens",
    "total_tokens",
)


class AgyClientError(RuntimeError):
    """Raised when an `agy` CLI invocation or response decode fails."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class AgyResponse:
    """Structured response returned by `AgyClient` calls."""

    status: str
    text: str
    parsed_json: Any
    conversation_id: str
    duration_seconds: float
    num_turns: int
    usage: dict[str, Any]
    raw_envelope: dict[str, Any]


def _coerce_non_negative_int(value: Any, *, field_name: str, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")
    return value


def _coerce_non_negative_duration(value: Any, *, field_name: str = "duration") -> float:
    if value is None:
        return 0.0
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{field_name} must be a finite number >= 0")
    return float(value)


def _parse_usage_tokens(usage: Mapping[str, Any]) -> dict[str, int]:
    return {
        key: _coerce_non_negative_int(usage.get(key), field_name=f"usage.{key}")
        for key in _USAGE_TOKEN_FIELDS
    }


@dataclass
class UsageTotals:
    """Accumulates call counts, failures, latency, and token usage across calls."""

    calls: int = 0
    failures: int = 0
    duration_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cache_read_tokens: int = 0
    total_tokens: int = 0

    def add(self, usage: Mapping[str, Any] | None, duration: float = 0.0) -> None:
        """Record a completed call's token usage and duration."""
        self._accumulate(usage, duration, is_failure=False)

    def add_failure(
        self, usage: Mapping[str, Any] | None = None, duration: float = 0.0
    ) -> None:
        """Record a failed attempt and any consumed tokens/duration from its envelope."""
        self._accumulate(usage, duration, is_failure=True)

    def _accumulate(
        self,
        usage: Mapping[str, Any] | None,
        duration: float,
        *,
        is_failure: bool,
    ) -> None:
        validated_duration = _coerce_non_negative_duration(
            duration, field_name="duration"
        )
        parsed_tokens: dict[str, int] = {}
        if usage is not None:
            if not isinstance(usage, Mapping):
                raise ValueError("usage must be a mapping or None")
            parsed_tokens = _parse_usage_tokens(usage)

        if is_failure:
            self.failures += 1
        else:
            self.calls += 1

        self.duration_seconds += validated_duration
        if not parsed_tokens:
            return
        self.input_tokens += parsed_tokens["input_tokens"]
        self.output_tokens += parsed_tokens["output_tokens"]
        self.thinking_tokens += parsed_tokens["thinking_tokens"]
        self.cache_read_tokens += parsed_tokens["cache_read_tokens"]
        self.total_tokens += parsed_tokens["total_tokens"]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary dictionary."""
        return {
            "calls": self.calls,
            "failures": self.failures,
            "duration_seconds": self.duration_seconds,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "total_tokens": self.total_tokens,
        }


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {value!r} is not allowed")


def _strict_json_loads(raw: str, *, error_prefix: str) -> Any:
    try:
        return json.loads(raw, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise AgyClientError(f"{error_prefix}: {exc}") from exc


def strip_code_fences(text: str) -> str:
    """Strip a single outer Markdown code fence block when present."""
    if not isinstance(text, str):
        raise AgyClientError(f"Expected string text, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        inner = match.group(1).strip()
        # Reject adjacent fenced blocks (e.g. ```json {...} ```\n```json {...} ```).
        if any(line.strip().startswith("```") for line in _LINE_SPLIT_RE.split(inner)):
            return stripped
        return inner
    return stripped


def extract_json_payload(text: str) -> Any:
    """Strictly decode a JSON payload after stripping optional Markdown code fences."""
    cleaned = strip_code_fences(text)
    if not cleaned:
        raise AgyClientError("Empty response text; expected JSON payload")
    return _strict_json_loads(cleaned, error_prefix="Invalid JSON payload")


def _validate_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or "\x00" in value or not value.strip():
        raise ValueError(f"{name} must be a non-empty string without NUL bytes")
    return value


def _validate_path_arg(value: str | Path, name: str) -> str:
    if isinstance(value, Path):
        text = str(value)
    elif isinstance(value, str):
        text = value
    else:
        raise ValueError(f"{name} must be a string or Path")
    if "\x00" in text or not text.strip():
        raise ValueError(f"{name} must be a non-empty path without NUL bytes")
    return text


def _validate_timeout_seconds(timeout_seconds: int | float) -> float:
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be a finite number > 0")
    return float(timeout_seconds)


def _validate_grace_seconds(grace_seconds: int | float) -> float:
    if (
        isinstance(grace_seconds, bool)
        or not isinstance(grace_seconds, (int, float))
        or not math.isfinite(grace_seconds)
        or grace_seconds < 0
    ):
        raise ValueError("timeout_grace_seconds must be a finite number >= 0")
    return float(grace_seconds)


def _validate_max_retries(max_retries: int) -> int:
    if (
        isinstance(max_retries, bool)
        or not isinstance(max_retries, int)
        or max_retries < 0
    ):
        raise ValueError("max_retries must be a non-negative integer")
    return max_retries


def _format_timeout_flag(timeout_seconds: float) -> str:
    if timeout_seconds.is_integer():
        return f"{int(timeout_seconds)}s"
    formatted = f"{timeout_seconds:.9f}".rstrip("0").rstrip(".")
    if not formatted or formatted == "0":
        raise ValueError("timeout_seconds must be at least 1e-9 seconds")
    return f"{formatted}s"


def _coerce_add_dirs(add_dirs: Sequence[str | Path], name: str = "add_dirs") -> tuple[str, ...]:
    if isinstance(add_dirs, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of paths, not {type(add_dirs).__name__}")
    return tuple(_validate_path_arg(d, f"{name} entry") for d in add_dirs)


def build_agy_command(
    prompt: str,
    *,
    agy_bin: str = "agy",
    model: str = DEFAULT_MODEL,
    effort: str | None = None,
    schema_path: str | Path | None = None,
    add_dirs: Sequence[str | Path] = (),
    no_server: bool = True,
    disable_slash_commands: bool = True,
    timeout_seconds: int | float = 120,
) -> list[str]:
    """Construct the CLI argument list for non-interactive `agy -p` execution."""
    _validate_non_empty_str(prompt, "prompt")
    _validate_non_empty_str(agy_bin, "agy_bin")
    _validate_non_empty_str(model, "model")
    validated_timeout = _validate_timeout_seconds(timeout_seconds)
    if effort is not None:
        _validate_non_empty_str(effort, "effort")
    validated_schema_path = (
        _validate_path_arg(schema_path, "schema_path")
        if schema_path is not None
        else None
    )
    validated_add_dirs = _coerce_add_dirs(add_dirs, "add_dirs")

    cmd: list[str] = [
        agy_bin,
        "-p",
        prompt,
        "--model",
        model,
        "--output-format",
        "json",
        "--print-timeout",
        _format_timeout_flag(validated_timeout),
    ]
    if effort is not None:
        cmd.extend(["--effort", effort])
    if validated_schema_path is not None:
        cmd.extend(["--json-schema", validated_schema_path])
    for directory in validated_add_dirs:
        cmd.extend(["--add-dir", directory])
    if no_server:
        cmd.append("--no-server")
    if disable_slash_commands:
        cmd.append("--disable-slash-commands")
    return cmd


def _default_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout,
    )


def _snippet(text: str | None, limit: int = 240) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[:limit]}..."


def _parse_models_output(stdout: str) -> list[str]:
    models: list[str] = []
    # Split logical lines on LF/CRLF only so intra-line CR overwrites remain intact.
    for raw_line in _LINE_SPLIT_RE.split(stdout):
        cr_parts = [_ANSI_ESCAPE_RE.sub("", part).strip() for part in raw_line.split("\r")]
        non_empty_parts = [part for part in cr_parts if part]
        if not non_empty_parts:
            continue
        line = non_empty_parts[-1]
        if line[0] in _SPINNER_PREFIX_CHARS or line.endswith(("...", ":")):
            continue
        parts = line.split(None, 1)
        first_token = parts[0]
        if not _MODEL_ID_RE.match(first_token):
            continue
        if len(parts) > 1:
            if _COLUMN_GAP_RE.search(line):
                models.append(first_token)
        elif "-" in first_token:
            models.append(first_token)
    return models


class _AttemptFailure(AgyClientError):
    """Internal error carrying any burned usage/duration from a failed envelope."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = True,
        usage: Mapping[str, Any] | None = None,
        duration_seconds: float = 0.0,
    ) -> None:
        super().__init__(message, retryable=retryable)
        self.usage = dict(usage) if isinstance(usage, Mapping) else None
        self.duration_seconds = duration_seconds


class AgyClient:
    """Client wrapper for `agy -p` with JSON parsing, retries, and usage tracking.

    Transient failures (timeouts, non-zero CLI exit codes except 126/127,
    malformed output, non-SUCCESS status) are retried up to `max_retries` times.
    Permanent OS launch errors (`FileNotFoundError`, `PermissionError`) and exit
    codes 126/127 fail immediately without retrying.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        agy_bin: str = "agy",
        effort: str | None = None,
        timeout_seconds: int | float = 120,
        timeout_grace_seconds: int | float = DEFAULT_TIMEOUT_GRACE_SECONDS,
        no_server: bool = True,
        disable_slash_commands: bool = True,
        default_add_dirs: Sequence[str | Path] = (),
        runner: Callable[[list[str], float], Any] | None = None,
        backend: str = "auto",
        api_key: str | None = None,
    ) -> None:
        if backend not in ("auto", "agy", "gemini-api", "vertex-ai"):
            raise ValueError(f"backend must be 'auto', 'agy', 'gemini-api', or 'vertex-ai', got {backend!r}")
        self.backend = backend
        self.api_key = api_key if api_key is not None else (os.environ.get("VERTEX_API_KEY") or os.environ.get("GEMINI_API_KEY", ""))
        self.gcp_project = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        self.gcp_location = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
        self.vertex_access_token = os.environ.get("VERTEX_ACCESS_TOKEN", "")
        self.agy_bin = _validate_non_empty_str(agy_bin, "agy_bin")
        self.model = _validate_non_empty_str(model, "model")
        if effort is not None:
            _validate_non_empty_str(effort, "effort")
        self.effort = effort
        self.timeout_seconds = _validate_timeout_seconds(timeout_seconds)
        self.timeout_grace_seconds = _validate_grace_seconds(timeout_grace_seconds)
        self.no_server = no_server
        self.disable_slash_commands = disable_slash_commands
        self.default_add_dirs = _coerce_add_dirs(default_add_dirs, "default_add_dirs")
        self.runner: Callable[[list[str], float], Any] = runner or _default_runner
        self.usage = UsageTotals()

    @property
    def usage_totals(self) -> UsageTotals:
        """Alias for `self.usage`."""
        return self.usage

    @property
    def _runner_timeout(self) -> float:
        return self.timeout_seconds + self.timeout_grace_seconds

    @property
    def resolved_backend(self) -> str:
        if self.backend == "agy":
            return "agy"
        if self.backend == "gemini-api":
            return "gemini-api"
        if self.backend == "vertex-ai":
            return "vertex-ai"
        # auto: prefer local agy CLI when available, otherwise use Gemini API if GEMINI_API_KEY is present
        if shutil.which(self.agy_bin) is not None or self.runner is not _default_runner:
            return "agy"
        if os.environ.get("VERTEX_API_KEY") or (self.gcp_project and self.vertex_access_token):
            return "vertex-ai"
        if self.api_key:
            return "gemini-api"
        return "agy"

    def generate_json(
        self,
        prompt: str,
        *,
        json_schema: Mapping[str, Any] | None = None,
        add_dirs: Sequence[str | Path] = (),
        max_retries: int = 1,
    ) -> AgyResponse:
        """Execute a prompt and strictly decode the response as JSON."""
        _validate_non_empty_str(prompt, "prompt")
        _validate_max_retries(max_retries)
        materialized_dirs = _coerce_add_dirs(add_dirs, "add_dirs")

        if json_schema is None:
            return self._run_with_retries(
                prompt,
                schema_path=None,
                add_dirs=materialized_dirs,
                max_retries=max_retries,
                expect_json=True,
            )

        if not isinstance(json_schema, Mapping):
            raise ValueError("json_schema must be a mapping when provided")

        tmp_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            encoding="utf-8",
            delete=False,
        )
        tmp_path = Path(tmp_file.name)
        try:
            json.dump(dict(json_schema), tmp_file, allow_nan=False)
            tmp_file.close()
            return self._run_with_retries(
                prompt,
                schema_path=tmp_path,
                add_dirs=materialized_dirs,
                max_retries=max_retries,
                expect_json=True,
            )
        finally:
            if not tmp_file.closed:
                tmp_file.close()
            tmp_path.unlink(missing_ok=True)

    def generate_text(
        self,
        prompt: str,
        *,
        add_dirs: Sequence[str | Path] = (),
        max_retries: int = 1,
    ) -> AgyResponse:
        """Execute a prompt and return the plain text response."""
        materialized_dirs = _coerce_add_dirs(add_dirs, "add_dirs")
        return self._run_with_retries(
            prompt,
            schema_path=None,
            add_dirs=materialized_dirs,
            max_retries=max_retries,
            expect_json=False,
        )

    def list_models(self) -> list[str]:
        """List available model IDs from `agy models`."""
        cmd = [self.agy_bin, "models"]
        try:
            result = self.runner(cmd, self._runner_timeout)
        except (FileNotFoundError, PermissionError) as exc:
            raise AgyClientError(
                f"Failed to run `agy models`: {exc}", retryable=False
            ) from exc
        except (subprocess.TimeoutExpired, OSError, UnicodeDecodeError) as exc:
            raise AgyClientError(f"Failed to run `agy models`: {exc}") from exc

        if result.returncode != 0:
            detail = _snippet(getattr(result, "stderr", "")) or _snippet(
                getattr(result, "stdout", "")
            )
            raise AgyClientError(
                f"`agy models` exited with code {result.returncode}: {detail or 'no output'}",
                retryable=result.returncode not in (126, 127),
            )
        return _parse_models_output(getattr(result, "stdout", "") or "")

    def _run_with_retries(
        self,
        prompt: str,
        *,
        schema_path: str | Path | None,
        add_dirs: Sequence[str | Path],
        max_retries: int,
        expect_json: bool,
    ) -> AgyResponse:
        _validate_max_retries(max_retries)

        combined_dirs = (*self.default_add_dirs, *add_dirs)
        cmd = build_agy_command(
            prompt,
            agy_bin=self.agy_bin,
            model=self.model,
            effort=self.effort,
            schema_path=schema_path,
            add_dirs=combined_dirs,
            no_server=self.no_server,
            disable_slash_commands=self.disable_slash_commands,
            timeout_seconds=self.timeout_seconds,
        )

        resolved = self.resolved_backend
        last_error: AgyClientError | None = None
        for _ in range(max_retries + 1):
            try:
                if resolved == "gemini-api":
                    response = self._invoke_gemini_api_once(prompt, expect_json=expect_json)
                elif resolved == "vertex-ai":
                    response = self._invoke_vertex_ai_once(prompt, expect_json=expect_json)
                else:
                    response = self._invoke_once(cmd, expect_json=expect_json)
            except _AttemptFailure as exc:
                self.usage.add_failure(exc.usage, exc.duration_seconds)
                last_error = exc
                if not exc.retryable:
                    raise
                continue
            except AgyClientError as exc:
                self.usage.add_failure()
                last_error = exc
                if not exc.retryable:
                    raise
                continue
            self.usage.add(response.usage, response.duration_seconds)
            return response

        assert last_error is not None
        raise last_error

    def _extract_envelope_usage_and_duration(
        self, envelope: Mapping[str, Any], elapsed: float
    ) -> tuple[dict[str, Any], float]:
        raw_duration = envelope.get("duration_seconds")
        duration_seconds = (
            float(raw_duration)
            if not isinstance(raw_duration, bool)
            and isinstance(raw_duration, (int, float))
            and math.isfinite(raw_duration)
            and raw_duration >= 0
            else elapsed
        )

        raw_usage = envelope.get("usage")
        usage: dict[str, Any] = {}
        if isinstance(raw_usage, Mapping):
            try:
                _parse_usage_tokens(raw_usage)
            except ValueError as exc:
                raise _AttemptFailure(
                    f"Malformed envelope field: {exc}",
                    duration_seconds=duration_seconds,
                ) from exc
            usage = dict(raw_usage)
        return usage, duration_seconds

    def _invoke_once(self, cmd: list[str], *, expect_json: bool) -> AgyResponse:
        started = time.monotonic()
        try:
            result = self.runner(cmd, self._runner_timeout)
        except (FileNotFoundError, PermissionError) as exc:
            elapsed = max(0.0, time.monotonic() - started)
            raise _AttemptFailure(
                f"Failed to invoke `agy`: {exc}",
                retryable=False,
                duration_seconds=elapsed,
            ) from exc
        except (subprocess.TimeoutExpired, OSError, UnicodeDecodeError) as exc:
            elapsed = max(0.0, time.monotonic() - started)
            raise _AttemptFailure(
                f"Failed to invoke `agy`: {exc}",
                duration_seconds=elapsed,
            ) from exc
        elapsed = max(0.0, time.monotonic() - started)

        if result.returncode != 0:
            detail = _snippet(getattr(result, "stderr", "")) or _snippet(
                getattr(result, "stdout", "")
            )
            raise _AttemptFailure(
                f"`agy` exited with code {result.returncode}: {detail or 'no output'}",
                retryable=result.returncode not in (126, 127),
                duration_seconds=elapsed,
            )

        stdout = getattr(result, "stdout", "") or ""
        try:
            envelope = _strict_json_loads(
                stdout,
                error_prefix=f"Invalid JSON envelope from `agy` (stdout={_snippet(stdout)!r})",
            )
        except AgyClientError as exc:
            raise _AttemptFailure(str(exc), duration_seconds=elapsed) from exc

        if not isinstance(envelope, dict):
            raise _AttemptFailure(
                f"Expected JSON object envelope from `agy`, got {type(envelope).__name__}",
                duration_seconds=elapsed,
            )

        usage, duration_seconds = self._extract_envelope_usage_and_duration(
            envelope, elapsed
        )

        status = str(envelope.get("status") or "")
        if status != "SUCCESS":
            detail = _snippet(str(envelope.get("error") or envelope.get("response") or ""))
            raise _AttemptFailure(
                f"`agy` returned non-SUCCESS status {status!r}: {detail or 'no detail'}",
                usage=usage,
                duration_seconds=duration_seconds,
            )

        response_text = envelope.get("response")
        if not isinstance(response_text, str):
            raise _AttemptFailure(
                "Missing or non-string 'response' field in `agy` envelope",
                usage=usage,
                duration_seconds=duration_seconds,
            )

        try:
            parsed_json = extract_json_payload(response_text) if expect_json else None
        except AgyClientError as exc:
            raise _AttemptFailure(
                str(exc),
                usage=usage,
                duration_seconds=duration_seconds,
            ) from exc

        try:
            num_turns = _coerce_non_negative_int(
                envelope.get("num_turns"), field_name="num_turns", default=0
            )
        except ValueError as exc:
            raise _AttemptFailure(
                f"Malformed envelope field: {exc}",
                usage=usage,
                duration_seconds=duration_seconds,
            ) from exc

        return AgyResponse(
            status=status,
            text=response_text,
            parsed_json=parsed_json,
            conversation_id=str(envelope.get("conversation_id") or ""),
            duration_seconds=duration_seconds,
            num_turns=num_turns,
            usage=usage,
            raw_envelope=envelope,
        )

    def _invoke_gemini_api_once(self, prompt: str, *, expect_json: bool) -> AgyResponse:
        if not self.api_key:
            raise _AttemptFailure(
                "GEMINI_API_KEY is required when using backend='gemini-api'",
                retryable=False,
            )
        started = time.monotonic()
        model_id = self.model
        if model_id.startswith("models/"):
            model_id = model_id[len("models/"):]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        gen_cfg: dict[str, Any] = {"temperature": 0.7}
        if expect_json:
            gen_cfg["responseMimeType"] = "application/json"
        body = json.dumps(
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
                "User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            elapsed = max(0.0, time.monotonic() - started)
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            retryable = exc.code in (429, 500, 502, 503, 504)
            raise _AttemptFailure(
                f"Gemini API HTTP {exc.code}: {detail}",
                retryable=retryable,
                duration_seconds=elapsed,
            ) from exc
        except Exception as exc:
            elapsed = max(0.0, time.monotonic() - started)
            raise _AttemptFailure(
                f"Gemini API request failed: {exc}",
                retryable=True,
                duration_seconds=elapsed,
            ) from exc
        elapsed = max(0.0, time.monotonic() - started)

        try:
            payload = _strict_json_loads(raw, error_prefix="Invalid JSON from Gemini API")
        except AgyClientError as exc:
            raise _AttemptFailure(str(exc), duration_seconds=elapsed) from exc

        candidates = payload.get("candidates") or []
        parts = (((candidates[0].get("content") or {}).get("parts")) if candidates else None) or []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        if not text.strip():
            raise _AttemptFailure(
                f"Empty candidate text from Gemini API: {_snippet(raw)}",
                duration_seconds=elapsed,
            )

        meta = payload.get("usageMetadata") or {}
        usage = {
            "input_tokens": int(meta.get("promptTokenCount") or 0),
            "output_tokens": int(meta.get("candidatesTokenCount") or 0),
            "thinking_tokens": int(meta.get("thoughtsTokenCount") or 0),
            "cache_read_tokens": int(meta.get("cachedContentTokenCount") or 0),
            "total_tokens": int(meta.get("totalTokenCount") or 0),
        }
        try:
            parsed_json = extract_json_payload(text) if expect_json else None
        except AgyClientError as exc:
            raise _AttemptFailure(str(exc), usage=usage, duration_seconds=elapsed) from exc

        return AgyResponse(
            status="SUCCESS",
            text=text,
            parsed_json=parsed_json,
            conversation_id="",
            duration_seconds=elapsed,
            num_turns=1,
            usage=usage,
            raw_envelope=payload,
        )

    def _invoke_vertex_ai_once(self, prompt: str, *, expect_json: bool) -> AgyResponse:
        started = time.monotonic()
        model_id = self.model
        if model_id.startswith("models/"):
            model_id = model_id[len("models/"):]
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)",
        }
        if self.gcp_project and self.vertex_access_token:
            host = "aiplatform.googleapis.com" if self.gcp_location == "global" else f"{self.gcp_location}-aiplatform.googleapis.com"
            url = (
                f"https://{host}/v1/projects/{self.gcp_project}"
                f"/locations/{self.gcp_location}/publishers/google/models/{model_id}:generateContent"
            )
            headers["Authorization"] = f"Bearer {self.vertex_access_token}"
        elif self.api_key:
            url = f"https://aiplatform.googleapis.com/v1/publishers/google/models/{model_id}:generateContent"
            headers["x-goog-api-key"] = self.api_key
        else:
            raise _AttemptFailure(
                "VERTEX_API_KEY or (GOOGLE_CLOUD_PROJECT + VERTEX_ACCESS_TOKEN) is required for backend='vertex-ai'",
                retryable=False,
            )

        gen_cfg: dict[str, Any] = {"temperature": 0.7}
        if expect_json:
            gen_cfg["responseMimeType"] = "application/json"
        body = json.dumps(
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            elapsed = max(0.0, time.monotonic() - started)
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            retryable = exc.code in (429, 500, 502, 503, 504)
            raise _AttemptFailure(
                f"Vertex AI HTTP {exc.code}: {detail}",
                retryable=retryable,
                duration_seconds=elapsed,
            ) from exc
        except Exception as exc:
            elapsed = max(0.0, time.monotonic() - started)
            raise _AttemptFailure(
                f"Vertex AI request failed: {exc}",
                retryable=True,
                duration_seconds=elapsed,
            ) from exc
        elapsed = max(0.0, time.monotonic() - started)

        try:
            payload = _strict_json_loads(raw, error_prefix="Invalid JSON from Vertex AI")
        except AgyClientError as exc:
            raise _AttemptFailure(str(exc), duration_seconds=elapsed) from exc

        candidates = payload.get("candidates") or []
        parts = (((candidates[0].get("content") or {}).get("parts")) if candidates else None) or []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        if not text.strip():
            raise _AttemptFailure(
                f"Empty candidate text from Vertex AI: {_snippet(raw)}",
                duration_seconds=elapsed,
            )

        meta = payload.get("usageMetadata") or {}
        usage = {
            "input_tokens": int(meta.get("promptTokenCount") or 0),
            "output_tokens": int(meta.get("candidatesTokenCount") or 0),
            "thinking_tokens": int(meta.get("thoughtsTokenCount") or 0),
            "cache_read_tokens": int(meta.get("cachedContentTokenCount") or 0),
            "total_tokens": int(meta.get("totalTokenCount") or 0),
        }
        try:
            parsed_json = extract_json_payload(text) if expect_json else None
        except AgyClientError as exc:
            raise _AttemptFailure(str(exc), usage=usage, duration_seconds=elapsed) from exc

        return AgyResponse(
            status="SUCCESS",
            text=text,
            parsed_json=parsed_json,
            conversation_id="",
            duration_seconds=elapsed,
            num_turns=1,
            usage=usage,
            raw_envelope=payload,
        )
