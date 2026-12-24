"""Secret detection and redaction guards for obsidian-memory."""

from __future__ import annotations

import re
from dataclasses import dataclass

_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----.*?-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----",
    re.DOTALL,
)
_CLI_TOKEN_RE = re.compile(
    r"(--token(?:\s+|=))([\"']?)([A-Za-z0-9._~+/=-]{12,})\2"
)
_BEARER_TOKEN_RE = re.compile(
    r"(?i)(Bearer\s+)([A-Za-z0-9._~+/=-]{12,})"
)
_ASSIGNMENT_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])"
    r"((?:[\"']?(?:token|password|passwd|api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)[\"']?)"
    r"\s*[:=]\s*)"
    r"(?:"
    r"([\"'])([^\r\n\"']{12,})\2"
    r"|"
    r"([^\s\"'`,;]{12,})"
    r")"
)
_JWT_RE = re.compile(
    r"\b(eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})\b"
)

_PLACEHOLDER_PREFIXES = ("[REDACTED", "<REDACTED", "${", "{{", "***", "...")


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
    if len(secret) <= 8:
        return "***"
    return f"{secret[:4]}...({len(secret)} chars)"


def _is_placeholder_value(value: str) -> bool:
    """Return True if value looks like an already-redacted token or template var."""
    return value.startswith(_PLACEHOLDER_PREFIXES)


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

    def replace_assignment(match: re.Match[str]) -> str:
        prefix, quote, quoted_val, bare_val = match.groups()
        value = quoted_val if quoted_val is not None else bare_val
        if _is_placeholder_value(value):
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
    updated = _BEARER_TOKEN_RE.sub(replace_bearer, updated)
    updated = _ASSIGNMENT_RE.sub(replace_assignment, updated)
    updated = _JWT_RE.sub(replace_jwt, updated)
    return updated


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
            for seg in before.splitlines(keepends=True):
                chunks.append(_redact_single_line(seg, current_line, findings))
                if seg.endswith(("\n", "\r")):
                    current_line += 1

        pem_text = pem_match.group(0)
        findings.append(
            RedactionFinding(
                kind="pem_private_key",
                line_number=current_line,
                preview=_safe_preview(pem_text, is_pem=True),
            )
        )
        chunks.append("[REDACTED:pem_private_key]")
        current_line += pem_text.count("\n")
        cursor = pem_match.end()

    tail = text[cursor:]
    if tail:
        for seg in tail.splitlines(keepends=True):
            chunks.append(_redact_single_line(seg, current_line, findings))
            if seg.endswith(("\n", "\r")):
                current_line += 1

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
