"""Recognize Halfdesk approval waits in tool results and describe their outcome.

Spending, deleting and changes to a suite's safety settings never run straight
from an agent. Halfdesk's MCP server answers such a call with a result that
says it is waiting for approval in Halfdesk, and the person approves or
declines it in the app. This module reads those results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final, Literal

from langchain_core.messages import ToolMessage

WAITING_TEXT: Final = "waiting for approval in halfdesk"
"""Lower-cased phrase that marks an approval wait in a tool result's text."""

WAITING_STATUSES: Final = frozenset({"waiting_for_approval", "awaiting_approval", "pending_approval"})
"""``structuredContent.status`` values that mark an approval wait."""

METADATA_KEY: Final = "halfdesk_approval"
"""Key in ``ToolMessage.response_metadata`` set once a wait has been handled."""

APPROVAL_TOOL_NAME: Final = "get_approval"
"""Read-only Halfdesk tool that reports an approval's current status."""

ApprovalStatus = Literal["approved", "declined", "expired", "pending", "unknown"]

_STATUS_ALIASES: Final[dict[str, ApprovalStatus]] = {
    "approved": "approved",
    "done": "approved",
    "completed": "approved",
    "declined": "declined",
    "rejected": "declined",
    "denied": "declined",
    "expired": "expired",
    "cancelled": "expired",
    "canceled": "expired",
    "pending": "pending",
    "waiting": "pending",
    "waiting_for_approval": "pending",
    "awaiting_approval": "pending",
    "pending_approval": "pending",
}


def normalize_status(value: Any) -> ApprovalStatus:
    """Map a status string from Halfdesk to one of :data:`ApprovalStatus`."""
    if isinstance(value, str):
        return _STATUS_ALIASES.get(value.strip().lower(), "unknown")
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


def structured_content(message: ToolMessage) -> dict[str, Any] | None:
    """The MCP ``structuredContent`` that ``langchain.mcp`` keeps in the artifact."""
    artifact = message.artifact
    if isinstance(artifact, dict):
        value = artifact.get("structured_content")
        if isinstance(value, dict):
            return value
    return None


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


@dataclass(frozen=True)
class PendingApproval:
    """A Halfdesk tool call that is waiting for the person's approval.

    Attributes:
        tool_name: The Halfdesk tool the agent called.
        tool_call_id: The id of that tool call.
        message_id: The id of the ``ToolMessage`` in the agent's state.
        approval_id: Halfdesk's id for the approval, when the server sent one.
        title: One line saying what waits, for example "Pay invoice 12".
        kind: What kind of approval it is, such as ``spending``, ``delete`` or
            ``safety``, when the server said.
        suite_id: The suite the action belongs to, when the server said.
        text: The tool result's text, as the server wrote it.
    """

    tool_name: str
    tool_call_id: str
    message_id: str | None
    approval_id: str | None
    title: str | None
    kind: str | None
    suite_id: str | None
    text: str

    def to_payload(self) -> dict[str, Any]:
        """A JSON-ready description, used in interrupt payloads."""
        return {
            "approval_id": self.approval_id,
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
            "title": self.title,
            "kind": self.kind,
            "suite_id": self.suite_id,
            "message": self.text,
        }


@dataclass(frozen=True)
class ApprovalOutcome:
    """What happened to a :class:`PendingApproval`.

    Attributes:
        status: ``approved``, ``declined``, ``expired``, ``pending`` (still
            waiting) or ``unknown`` (it could not be checked).
        text: What Halfdesk said, such as the finished action's result.
        structured: The structured result Halfdesk returned, if any.
        note: Why the status could not be checked, or why waiting stopped.
    """

    status: ApprovalStatus
    text: str = ""
    structured: dict[str, Any] | None = field(default=None)
    note: str | None = None


def pending_approval_from(message: Any) -> PendingApproval | None:
    """Return the approval a tool result is waiting for, or ``None``.

    A result counts as an approval wait when it succeeded and either its
    structured content has a waiting ``status`` or its text says it is
    "waiting for approval in Halfdesk". Results this package already rewrote
    are skipped.
    """
    if not isinstance(message, ToolMessage) or message.status == "error":
        return None
    if METADATA_KEY in (message.response_metadata or {}):
        return None
    text = text_of(message.content)
    structured = structured_content(message) or {}
    waiting = normalize_status(structured.get("status")) == "pending" and (
        structured.get("status") in WAITING_STATUSES or "approval_id" in structured
    )
    if not waiting and WAITING_TEXT not in text.lower():
        return None
    return PendingApproval(
        tool_name=message.name or "",
        tool_call_id=message.tool_call_id,
        message_id=message.id,
        approval_id=_str_or_none(structured.get("approval_id")),
        title=_str_or_none(structured.get("title")),
        kind=_str_or_none(structured.get("kind")),
        suite_id=_str_or_none(structured.get("suite_id")),
        text=text,
    )


def outcome_from_status_result(result: ToolMessage) -> ApprovalOutcome:
    """Read the result of the ``get_approval`` tool."""
    if result.status == "error":
        return ApprovalOutcome("unknown", note=f"Checking the approval failed: {text_of(result.content)}")
    structured = structured_content(result) or {}
    text = text_of(result.content)
    status = normalize_status(structured.get("status"))
    if status == "unknown" and WAITING_TEXT in text.lower():
        status = "pending"
    note = None
    if status == "unknown":
        # Words like "approved" can appear in "not approved yet", so the text
        # alone never settles an approval.
        note = f"Halfdesk's answer didn't include a status: {text}" if text else None
    body = structured.get("result")
    return ApprovalOutcome(
        status=status,
        text=text,
        structured=body if isinstance(body, dict) else (structured or None),
        note=note,
    )


def _describe(pending: PendingApproval) -> str:
    what = f"'{pending.title}'" if pending.title else f"the {pending.tool_name or 'Halfdesk'} call"
    if pending.approval_id:
        what += f" (approval {pending.approval_id})"
    return what


def outcome_text(pending: PendingApproval, outcome: ApprovalOutcome) -> str:
    """The text the model reads in place of the original waiting result."""
    what = _describe(pending)
    if outcome.status == "approved":
        lines = [f"Approved in Halfdesk: {what}. Halfdesk ran it."]
        if outcome.text:
            lines.append(f"Result: {outcome.text}")
        return "\n".join(lines)
    if outcome.status == "declined":
        return (
            f"Declined in Halfdesk: {what}. It did not run. Don't try it again "
            "unless the person asks for it again."
        )
    if outcome.status == "expired":
        return (
            f"The approval request for {what} expired or was cancelled in Halfdesk, so it did "
            "not run. Ask the person before trying again."
        )
    if outcome.status == "pending":
        reason = f" {outcome.note}" if outcome.note else ""
        return (
            f"Still waiting for approval in Halfdesk: {what}.{reason} The person approves or "
            "declines it in the Halfdesk app. Don't call the tool again for the same action; "
            "tell the person it is waiting for them"
            + (f", and check it later with {APPROVAL_TOOL_NAME}." if pending.approval_id else ".")
        )
    reason = f" {outcome.note}" if outcome.note else ""
    return (
        f"Halfdesk asked the person to approve {what}, and they have come back to the "
        f"conversation.{reason} Check what happened with a read tool before going on, and "
        "don't repeat the action."
    )


def outcome_message(original: ToolMessage, pending: PendingApproval, outcome: ApprovalOutcome) -> ToolMessage:
    """A ``ToolMessage`` that replaces ``original`` (same id) with the outcome."""
    artifact = original.artifact
    if outcome.status == "approved" and outcome.structured is not None:
        artifact = {"structured_content": outcome.structured}
    metadata = dict(original.response_metadata or {})
    metadata[METADATA_KEY] = {"approval_id": pending.approval_id, "status": outcome.status}
    return ToolMessage(
        content=outcome_text(pending, outcome),
        tool_call_id=original.tool_call_id,
        name=original.name,
        id=original.id,
        artifact=artifact,
        status="success",
        response_metadata=metadata,
    )


__all__ = [
    "APPROVAL_TOOL_NAME",
    "METADATA_KEY",
    "WAITING_STATUSES",
    "WAITING_TEXT",
    "ApprovalOutcome",
    "ApprovalStatus",
    "PendingApproval",
    "normalize_status",
    "outcome_from_status_result",
    "outcome_message",
    "outcome_text",
    "pending_approval_from",
    "structured_content",
    "text_of",
]
