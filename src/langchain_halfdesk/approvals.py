"""Recognize Halfdesk approval waits in tool results and describe their outcome.

Spending money, deleting, and changes to a suite's gates, keys, domains or MCP
servers never run straight from an agent. Halfdesk's MCP server
(``halfdesk-mcp``) answers such a call with a result like this, as JSON in the
tool result's text::

    {"status": "waiting_for_approval", "approvalId": "gate:<runId>:<stepId>",
     "where": "halfdesk", "what": "Buy the voice-over · Run 2",
     "message": "Waiting for approval in Halfdesk: ..."}

The person approves or rejects it in the Halfdesk app. The read-only
``approvals_check`` tool (``{"approvalId": ..., "waitSeconds": 0..100}``)
reports ``waiting_for_approval``, ``approved`` (with ``result`` when Halfdesk
ran it), ``rejected`` (with an optional ``note``), ``failed`` (with ``error``)
or ``gone`` (with ``message``). Keeping a suite change with ``suites_review``
can also return ``{"status": "kept", ..., "safetyWaiting": <a wait>}``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from langchain_core.messages import ToolMessage

WAITING_STATUS: Final = "waiting_for_approval"
"""``status`` of a result that waits for a click in Halfdesk."""

WAITING_TEXT: Final = "waiting for approval in halfdesk"
"""Lower-cased phrase that marks a wait when a result isn't JSON."""

NESTED_WAIT_KEY: Final = "safetyWaiting"
"""Key under which a kept suite change carries the wait for its safety part."""

METADATA_KEY: Final = "halfdesk_approval"
"""Key in ``ToolMessage.response_metadata`` set once a wait has been handled."""

APPROVAL_TOOL_NAME: Final = "approvals_check"
"""Read-only Halfdesk tool that reports an approval's current status."""

MAX_WAIT_SECONDS: Final = 100
"""The most ``approvals_check`` accepts for ``waitSeconds``."""

KINDS: Final[dict[str, str]] = {
    "gate": "a step that spends money or deletes",
    "ask": "deleting a record",
    "review": "a suite change that deletes files",
    "safety": "a change to a suite's gates, keys, domains or MCP servers",
    "import": "an import with scripts, MCP servers or keys",
}
"""What each ``approvalId`` prefix stands for."""

ApprovalStatus = Literal["approved", "rejected", "failed", "gone", "pending", "unknown"]

_STATUSES: Final[dict[str, ApprovalStatus]] = {
    "approved": "approved",
    "rejected": "rejected",
    "failed": "failed",
    "gone": "gone",
    WAITING_STATUS: "pending",
}


def normalize_status(value: Any) -> ApprovalStatus:
    """Map a ``status`` from ``approvals_check`` to one of :data:`ApprovalStatus`."""
    if isinstance(value, str):
        return _STATUSES.get(value.strip().lower(), "unknown")
    return "unknown"


def text_of(content: Any) -> str:
    """Plain text of a message's content (a string or a list of blocks)."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif (
                isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
            ):
                parts.append(block["text"])
    return "\n".join(parts)


def result_payload(message: ToolMessage) -> dict[str, Any] | None:
    """The JSON object a Halfdesk tool returned, or ``None``.

    ``halfdesk-mcp`` puts it in the result's text. MCP ``structuredContent``,
    which ``langchain.mcp`` keeps in the artifact, is read first in case a later
    server sends it there too.
    """
    artifact = message.artifact
    if isinstance(artifact, dict) and isinstance(artifact.get("structured_content"), dict):
        return artifact["structured_content"]
    text = text_of(message.content).strip()
    if not text.startswith("{"):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def kind_of(approval_id: str | None) -> str | None:
    """The kind of approval, from its id's prefix (``gate``, ``ask``, ``review``, ``safety``, ``import``)."""
    if not approval_id or ":" not in approval_id:
        return None
    prefix = approval_id.split(":", 1)[0]
    return prefix if prefix in KINDS else None


@dataclass(frozen=True)
class PendingApproval:
    """A Halfdesk tool call that is waiting for a click in the Halfdesk app.

    Attributes:
        tool_name: The Halfdesk tool the agent called.
        tool_call_id: The id of that tool call.
        message_id: The id of the ``ToolMessage`` in the agent's state.
        approval_id: Halfdesk's ``approvalId``, for ``approvals_check``.
        kind: The id's prefix: ``gate``, ``ask``, ``review``, ``safety`` or
            ``import``. ``None`` when the id has another form.
        what: One line saying what waits, for example "Buy the voice-over · Run 2".
        message: Halfdesk's message, starting "Waiting for approval in Halfdesk".
        nested: True when the wait came inside another result (the
            ``safetyWaiting`` of a kept suite change), which itself succeeded.
    """

    tool_name: str
    tool_call_id: str
    message_id: str | None
    approval_id: str | None
    kind: str | None
    what: str | None
    message: str
    nested: bool = False

    def to_payload(self) -> dict[str, Any]:
        """A JSON-ready description, used in interrupt payloads."""
        return {
            "approval_id": self.approval_id,
            "kind": self.kind,
            "what": self.what,
            "message": self.message,
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
        }


@dataclass(frozen=True)
class ApprovalOutcome:
    """What happened to a :class:`PendingApproval`.

    Attributes:
        status: ``approved``, ``rejected``, ``failed``, ``gone``, ``pending``
            (still waiting) or ``unknown`` (it could not be checked).
        detail: Halfdesk's ``note``, ``error`` or ``message``, if any.
        result: What Halfdesk returned when it ran the approved action, if any.
        note: Why the status could not be checked, or why waiting stopped.
    """

    status: ApprovalStatus
    detail: str | None = None
    result: Any = field(default=None)
    note: str | None = None


def pending_approval_from(message: Any) -> PendingApproval | None:
    """Return the approval a tool result is waiting for, or ``None``.

    A result waits when its JSON has ``"status": "waiting_for_approval"``, or
    carries such an object under ``safetyWaiting``. A result that isn't JSON
    but says "Waiting for approval in Halfdesk" counts too, without an id.
    Error results, and results this package already rewrote, are skipped.
    """
    if not isinstance(message, ToolMessage) or message.status == "error":
        return None
    if METADATA_KEY in (message.response_metadata or {}):
        return None
    payload = result_payload(message)
    wait: dict[str, Any] | None = None
    nested = False
    if payload is not None:
        if payload.get("status") == WAITING_STATUS:
            wait = payload
        elif (
            isinstance(payload.get(NESTED_WAIT_KEY), dict)
            and payload[NESTED_WAIT_KEY].get("status") == WAITING_STATUS
        ):
            wait, nested = payload[NESTED_WAIT_KEY], True
        else:
            return None
    elif WAITING_TEXT in text_of(message.content).lower():
        wait = {}
    else:
        return None
    approval_id = _str_or_none(wait.get("approvalId")) or _str_or_none(wait.get("approval_id"))
    return PendingApproval(
        tool_name=message.name or "",
        tool_call_id=message.tool_call_id,
        message_id=message.id,
        approval_id=approval_id,
        kind=kind_of(approval_id),
        what=_str_or_none(wait.get("what")),
        message=_str_or_none(wait.get("message")) or text_of(message.content),
        nested=nested,
    )


def outcome_from_check(result: ToolMessage) -> ApprovalOutcome:
    """Read the result of the ``approvals_check`` tool."""
    if result.status == "error":
        return ApprovalOutcome("unknown", note=f"Checking it failed: {text_of(result.content)}")
    payload = result_payload(result)
    if payload is None:
        text = text_of(result.content)
        if WAITING_TEXT in text.lower():
            return ApprovalOutcome("pending")
        # Words like "approved" can appear in "not approved yet", so text alone never settles it.
        return ApprovalOutcome("unknown", note=f"Halfdesk's answer had no status: {text}" if text else None)
    status = normalize_status(payload.get("status"))
    detail = next(
        (
            payload[key]
            for key in ("note", "error", "message")
            if isinstance(payload.get(key), str) and payload[key]
        ),
        None,
    )
    if status == "pending":
        detail = None
    return ApprovalOutcome(status, detail=detail, result=payload.get("result"))


def _describe(pending: PendingApproval) -> str:
    what = f"“{pending.what}”" if pending.what else f"the {pending.tool_name or 'Halfdesk'} call"
    if pending.approval_id:
        what += f" (approval {pending.approval_id})"
    return what


def _compact(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def outcome_text(pending: PendingApproval, outcome: ApprovalOutcome) -> str:
    """What the model reads about the wait once it is settled (or still open)."""
    what = _describe(pending)
    detail = f" {outcome.detail}" if outcome.detail else ""
    if outcome.status == "approved":
        lines = [f"Approved in Halfdesk: {what}. Don't call the tool again for it."]
        if outcome.result is not None:
            lines.append(f"Result: {_compact(outcome.result)}")
        return "\n".join(lines)
    if outcome.status == "rejected":
        return (
            f"Rejected in Halfdesk: {what}. It didn't happen.{detail} Don't try it again unless the "
            "person asks for it again."
        )
    if outcome.status == "failed":
        return f"Approved in Halfdesk, but it failed: {what}.{detail}"
    if outcome.status == "gone":
        return (
            f"Halfdesk no longer has the approval request for {what}.{detail} Check what happened "
            "with a read tool before trying again."
        )
    if outcome.status == "pending":
        reason = f" {outcome.note}" if outcome.note else ""
        check = f", and check it later with {APPROVAL_TOOL_NAME}" if pending.approval_id else ""
        return (
            f"Still waiting for approval in Halfdesk: {what}.{reason} The person approves or rejects it in "
            f"the Halfdesk app. Don't call the tool again for the same thing; tell the person it waits for "
            f"them{check}."
        )
    reason = f" {outcome.note}" if outcome.note else ""
    return (
        f"Halfdesk asked the person to approve {what}, and they came back to the conversation.{reason} "
        "Check what happened with a read tool before going on, and don't repeat the action."
    )


def outcome_message(original: ToolMessage, pending: PendingApproval, outcome: ApprovalOutcome) -> ToolMessage:
    """A ``ToolMessage`` that replaces ``original`` (same id) with the outcome.

    A top-level wait is replaced by the outcome. A nested wait keeps the
    original result (the suite change was kept) and adds the outcome under it.
    """
    text = outcome_text(pending, outcome)
    if pending.nested:
        text = f"{text_of(original.content)}\n\nThe safety part of this change: {text}"
    metadata = dict(original.response_metadata or {})
    metadata[METADATA_KEY] = {"approval_id": pending.approval_id, "status": outcome.status}
    artifact = original.artifact
    if outcome.status == "approved" and isinstance(outcome.result, dict) and not pending.nested:
        artifact = {"structured_content": outcome.result}
    return ToolMessage(
        content=text,
        tool_call_id=original.tool_call_id,
        name=original.name,
        id=original.id,
        artifact=artifact,
        status="success",
        response_metadata=metadata,
    )


__all__ = [
    "APPROVAL_TOOL_NAME",
    "KINDS",
    "MAX_WAIT_SECONDS",
    "METADATA_KEY",
    "NESTED_WAIT_KEY",
    "WAITING_STATUS",
    "WAITING_TEXT",
    "ApprovalOutcome",
    "ApprovalStatus",
    "PendingApproval",
    "kind_of",
    "normalize_status",
    "outcome_from_check",
    "outcome_message",
    "outcome_text",
    "pending_approval_from",
    "result_payload",
    "text_of",
]
