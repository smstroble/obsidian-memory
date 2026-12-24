"""Secret detection and redaction guards for obsidian-memory."""

from __future__ import annotations

import re
from dataclasses import dataclass

_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN (?:(?:[A-Z0-9]+ )*PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----"
    r".*?"
    r"-----END (?:(?:[A-Z0-9]+ )*PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----",
    re.DOTALL,
)
_UNCLOSED_PEM_RE = re.compile(
    r"-----BEGIN (?:(?:[A-Z0-9]+ )*PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----[^\r\n]*"
    r"(?:\r?\n(?:[A-Za-z0-9+/=]{16,}|(?:Proc-Type|DEK-Info|Version|Comment):[^\r\n]*))+",
)
_CLI_TOKEN_RE = re.compile(
    r"(--(?:token|password|passwd|api-key|apikey|secret(?:-key)?|access-token|auth-token)(?:\s+|=))"
    r"([\"'`]?)([^\s\"'`,;]{8,})\2"
)
_CLI_USER_PASS_RE = re.compile(
    r"(?<![A-Za-z0-9_-])((?:-u|--user)(?:\s+|=))([\"']?)([^\s:\"'`]+:)([^\s\"'`]{6,})\2"
)
_BEARER_TOKEN_RE = re.compile(
    r"(?i)(Bearer\s+)([A-Za-z0-9._~+/=-]{12,})"
)
_BASIC_AUTH_RE = re.compile(
    r"(?i)(Authorization\s*:\s*Basic\s+)([A-Za-z0-9+/=]{12,})"
)
_CREDENTIAL_URI_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.-]{1,15}://[^:\s/@\"'`<>]+:)([^@\s/\"'`<>]{6,})(@[^\s\"'`<>]+)"
)
_ASSIGNMENT_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])"
    r"("
    r"(?:[\"'`*]{0,2})"
    r"(?P<key>(?:[A-Za-z0-9_-]+[_-])?"
    r"(?:token|password|passwd|api[\s_-]?key|api[\s_-]?token|"
    r"secret(?:[\s_-]?access)?[\s_-]?key|access[\s_-]?token|"
    r"auth[\s_-]?token|client[\s_-]?secret|private[\s_-]?key))"
    r"(?:[\"'`*]{0,2})"
    r"\s*[:=]\s*"
    r"(?:\*{0,2}\s*)"
    r")"
    r"(?:"
    r"([\"'`])([^\r\n\"'`]{7,})\3"
    r"|"
    r"([^\s\"'`,;]{7,})"
    r")"
)
_PROVIDER_TOKEN_RE = re.compile(
    r"\b("
    r"gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|sk-(?:proj-|ant-[A-Za-z0-9_-]*-)?[A-Za-z0-9_-]{20,}"
    r"|sk_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|xox[baprs]-[0-9A-Za-z-]{10,}"
    r"|glpat-[0-9A-Za-z_-]{20,}"
    r")\b"
)
_JWT_RE = re.compile(
    r"\b(eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})\b"
)

_PLACEHOLDER_VALUE_RE = re.compile(
    r"^(?:"
    r"\[REDACTED(?::[a-z0-9_]+)?\]"
    r"|<REDACTED(?::[a-z0-9_]+)?>"
    r"|\$\{[A-Za-z0-9_.-]+\}"
    r"|\{\{[A-Za-z0-9_.-]+\}\}"
    r"|\*{3,}"
    r"|\.{3,}"
    r")$"
)
_NON_SECRET_WORDS = frozenset(
    {
        "changeme",
        "placeholder",
        "example",
        "redacted",
        "password",
        "your_password",
        "your-password",
        "your_api_key",
        "your-api-key",
        "your_token",
        "your-token",
        "none",
        "null",
        "true",
        "false",
    }
)


class SecretBlockedError(Exception):
    """Raised when unredacted secret material is detected prior to a vault write."""


@dataclass(frozen=True, slots=True)
class RedactionFinding:
    """Metadata describing a single detected secret occurrence."""

    kind: str
    line_number: int
    preview: str


def _safe_preview(secret: str, *, is_pem: bool = False) -> str:
    """Return a non-sensitive preview string for a detected secret."""
    if is_pem:
        header = secret.splitlines()[0].strip()
        return f"{header} ({len(secret)} chars)"
    return f"*** ({len(secret)} chars)"


def _is_placeholder_value(value: str) -> bool:
    """Return True if value is strictly an already-redacted placeholder or template var."""
    stripped = value.strip()
    if stripped.lower() in _NON_SECRET_WORDS:
        return True
    return bool(_PLACEHOLDER_VALUE_RE.match(stripped))


def _count_newlines(text: str) -> int:
    """Count line breaks across CRLF, LF, and bare CR."""
    return text.replace("\r\n", "\n").replace("\r", "\n").count("\n")


def _redact_single_line(
    line: str, line_number: int, findings: list[RedactionFinding]
) -> str:
    """Redact single-line secret patterns in priority order and append findings."""

    def replace_cli_token(match: re.Match[str]) -> str:
        prefix, quote, value = match.groups()
        if _is_placeholder_value(value):
            return match.group(0)
        findings.append(
            RedactionFinding(
                kind="cli_token",
                line_number=line_number,
                preview=_safe_preview(value),
            )
        )
        return f"{prefix}{quote}[REDACTED:cli_token]{quote}"

    def replace_cli_user_pass(match: re.Match[str]) -> str:
        flag, quote, user_part, password = match.groups()
        if _is_placeholder_value(password):
            return match.group(0)
        findings.append(
            RedactionFinding(
                kind="cli_token",
                line_number=line_number,
                preview=_safe_preview(password),
            )
        )
        return f"{flag}{quote}{user_part}[REDACTED:cli_token]{quote}"

    def replace_bearer(match: re.Match[str]) -> str:
        prefix, value = match.groups()
        if _is_placeholder_value(value):
            return match.group(0)
        findings.append(
            RedactionFinding(
                kind="bearer_token",
                line_number=line_number,
                preview=_safe_preview(value),
            )
        )
        return f"{prefix}[REDACTED:bearer_token]"

    def replace_basic_auth(match: re.Match[str]) -> str:
        prefix, value = match.groups()
        if _is_placeholder_value(value):
            return match.group(0)
        findings.append(
            RedactionFinding(
                kind="basic_auth",
                line_number=line_number,
                preview=_safe_preview(value),
            )
        )
        return f"{prefix}[REDACTED:basic_auth]"

    def replace_credential_uri(match: re.Match[str]) -> str:
        prefix, password, suffix = match.groups()
        if _is_placeholder_value(password):
            return match.group(0)
        findings.append(
            RedactionFinding(
                kind="uri_password",
                line_number=line_number,
                preview=_safe_preview(password),
            )
        )
        return f"{prefix}[REDACTED:uri_password]{suffix}"

    def replace_assignment(match: re.Match[str]) -> str:
        prefix = match.group(1)
        key_name = (match.group("key") or "").lower()
        quote = match.group(3)
        quoted_val = match.group(4)
        bare_val = match.group(5)
        value = quoted_val if quoted_val is not None else bare_val
        min_len = 7 if ("password" in key_name or "passwd" in key_name) else 12
        if len(value) < min_len or _is_placeholder_value(value):
            return match.group(0)
        findings.append(
            RedactionFinding(
                kind="secret_assignment",
                line_number=line_number,
                preview=_safe_preview(value),
            )
        )
        q = quote or ""
        return f"{prefix}{q}[REDACTED:secret_assignment]{q}"

    def replace_provider_token(match: re.Match[str]) -> str:
        value = match.group(1)
        findings.append(
            RedactionFinding(
                kind="provider_token",
                line_number=line_number,
                preview=_safe_preview(value),
            )
        )
        return "[REDACTED:provider_token]"

    def replace_jwt(match: re.Match[str]) -> str:
        value = match.group(1)
        findings.append(
            RedactionFinding(
                kind="jwt",
                line_number=line_number,
                preview=_safe_preview(value),
            )
        )
        return "[REDACTED:jwt]"

    updated = _CLI_TOKEN_RE.sub(replace_cli_token, line)
    updated = _CLI_USER_PASS_RE.sub(replace_cli_user_pass, updated)
    updated = _BEARER_TOKEN_RE.sub(replace_bearer, updated)
    updated = _BASIC_AUTH_RE.sub(replace_basic_auth, updated)
    updated = _CREDENTIAL_URI_RE.sub(replace_credential_uri, updated)
    updated = _ASSIGNMENT_RE.sub(replace_assignment, updated)
    updated = _PROVIDER_TOKEN_RE.sub(replace_provider_token, updated)
    updated = _JWT_RE.sub(replace_jwt, updated)
    return updated


def _redact_non_pem_segment(
    segment: str, start_line: int, findings: list[RedactionFinding]
) -> tuple[str, int]:
    """Redact unclosed PEM blocks and single-line secrets within a non-PEM slice."""
    out: list[str] = []
    cursor = 0
    current_line = start_line

    for unclosed_match in _UNCLOSED_PEM_RE.finditer(segment):
        before = segment[cursor : unclosed_match.start()]
        if before:
            for seg in before.splitlines(keepends=True):
                out.append(_redact_single_line(seg, current_line, findings))
                if seg.endswith(("\n", "\r")):
                    current_line += 1

        pem_text = unclosed_match.group(0)
        findings.append(
            RedactionFinding(
                kind="pem_private_key",
                line_number=current_line,
                preview=_safe_preview(pem_text, is_pem=True),
            )
        )
        out.append("[REDACTED:pem_private_key]")
        current_line += _count_newlines(pem_text)
        cursor = unclosed_match.end()

    tail = segment[cursor:]
    if tail:
        for seg in tail.splitlines(keepends=True):
            out.append(_redact_single_line(seg, current_line, findings))
            if seg.endswith(("\n", "\r")):
                current_line += 1

    return "".join(out), current_line


def redact_text(text: str) -> tuple[str, list[RedactionFinding]]:
    """Mask secret material in text and return (redacted_text, findings)."""
    if not text:
        return text, []

    findings: list[RedactionFinding] = []
    chunks: list[str] = []
    cursor = 0
    current_line = 1

    for pem_match in _PEM_BLOCK_RE.finditer(text):
        before = text[cursor : pem_match.start()]
        if before:
            redacted_before, current_line = _redact_non_pem_segment(
                before, current_line, findings
            )
            chunks.append(redacted_before)

        pem_text = pem_match.group(0)
        findings.append(
            RedactionFinding(
                kind="pem_private_key",
                line_number=current_line,
                preview=_safe_preview(pem_text, is_pem=True),
            )
        )
        chunks.append("[REDACTED:pem_private_key]")
        current_line += _count_newlines(pem_text)
        cursor = pem_match.end()

    tail = text[cursor:]
    if tail:
        redacted_tail, current_line = _redact_non_pem_segment(
            tail, current_line, findings
        )
        chunks.append(redacted_tail)

    return "".join(chunks), findings


def assert_no_secrets_for_write(text: str) -> None:
    """Raise SecretBlockedError if text contains any detectable secret material."""
    _, findings = redact_text(text)
    if findings:
        summary = ", ".join(
            f"{f.kind} (line {f.line_number})" for f in findings
        )
        raise SecretBlockedError(
            f"Write blocked due to detected secret material: {summary}"
        )
