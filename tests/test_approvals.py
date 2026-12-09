from __future__ import annotations

import json

import pytest
from langchain_core.messages import ToolMessage

from langchain_halfdesk.approvals import (
    METADATA_KEY,
    ApprovalOutcome,
    kind_of,
    normalize_status,
    outcome_from_check,
    outcome_message,
    outcome_text,
    pending_approval_from,
    result_payload,
)

GATE_ID = "gate:k2m9x7qa:action:pay#1"
WAIT = {
    "status": "waiting_for_approval",
    "approvalId": GATE_ID,
    "where": "halfdesk",
    "what": "Buy the voice-over · Run 2",
    "message": "Waiting for approval in Halfdesk: spending money always needs a click in Halfdesk.",
}


def tool_message(content: object, **kwargs: object) -> ToolMessage:
    if isinstance(content, dict):
        content = json.dumps(content)
    defaults = {"tool_call_id": "call_1", "name": "actions_run", "id": "msg-1"}
    defaults.update(kwargs)
    return ToolMessage(content=content, **defaults)  # type: ignore[arg-type]


def test_reads_the_wait_from_json_text() -> None:
    pending = pending_approval_from(tool_message(WAIT))
    assert pending is not None
    assert pending.to_payload() == {
        "approval_id": GATE_ID,
        "kind": "gate",
        "what": "Buy the voice-over · Run 2",
        "message": WAIT["message"],
        "tool_name": "actions_run",
        "tool_call_id": "call_1",
    }
    assert (pending.message_id, pending.nested) == ("msg-1", False)


def test_reads_the_wait_from_content_blocks() -> None:
    blocks = [{"type": "text", "text": json.dumps(WAIT), "id": "lc_1"}]
    pending = pending_approval_from(tool_message(blocks))
    assert pending is not None and pending.approval_id == GATE_ID


def test_reads_a_wait_nested_in_a_kept_review() -> None:
    safety = {**WAIT, "approvalId": "safety:k2m9x7qa", "what": "New MCP server"}
    pending = pending_approval_from(tool_message({"status": "kept", "review": {}, "safetyWaiting": safety}))
    assert pending is not None
    assert (pending.approval_id, pending.kind, pending.nested) == ("safety:k2m9x7qa", "safety", True)


def test_reads_structured_content_too() -> None:
    message = tool_message("see artifact", artifact={"structured_content": WAIT})
    assert result_payload(message) == WAIT
    assert pending_approval_from(message) is not None


def test_plain_text_wait_has_no_id() -> None:
    pending = pending_approval_from(tool_message("Waiting for approval in Halfdesk: delete inv-13."))
    assert pending is not None
    assert (pending.approval_id, pending.kind) == (None, None)


@pytest.mark.parametrize(
    "message",
    [
        tool_message({"status": "done", "runId": "r1"}),
        tool_message({"status": "kept", "review": {}, "safetyWaiting": None}),
        tool_message({"status": "not_approved", "message": "You said no in your agent. Nothing changed."}),
        tool_message(WAIT, status="error"),
        tool_message(WAIT, response_metadata={METADATA_KEY: {"status": "pending"}}),
        tool_message("{not json"),
        tool_message("[1, 2]"),
        "not a message",
    ],
)
def test_ignores_everything_else(message: object) -> None:
    assert pending_approval_from(message) is None


@pytest.mark.parametrize(
    ("approval_id", "kind"),
    [
        ("gate:r1:s1", "gate"),
        ("ask:row-1", "ask"),
        ("review:k2m9x7qa:rv1", "review"),
        ("safety:k2m9x7qa", "safety"),
        ("import:im1", "import"),
        ("other:1", None),
        ("nocolon", None),
        (None, None),
    ],
)
def test_kind_from_id(approval_id: str | None, kind: str | None) -> None:
    assert kind_of(approval_id) == kind


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("approved", "approved"),
        ("Rejected", "rejected"),
        ("failed", "failed"),
        ("gone", "gone"),
        ("waiting_for_approval", "pending"),
        ("something-new", "unknown"),
        (None, "unknown"),
    ],
)
def test_normalize_status(value: object, expected: str) -> None:
    assert normalize_status(value) == expected


def check_result(body: object, **kwargs: object) -> ToolMessage:
    return tool_message(body, name="approvals_check", **kwargs)


def test_check_approved_keeps_the_result() -> None:
    outcome = outcome_from_check(
        check_result({"status": "approved", "approvalId": GATE_ID, "what": "x", "result": {"paid": True}})
    )
    assert (outcome.status, outcome.result, outcome.detail) == ("approved", {"paid": True}, None)


@pytest.mark.parametrize(
    ("body", "status", "detail"),
    [
        ({"status": "rejected", "note": "Not now."}, "rejected", "Not now."),
        ({"status": "rejected"}, "rejected", None),
        ({"status": "failed", "error": "Card declined."}, "failed", "Card declined."),
        ({"status": "gone", "message": "Halfdesk restarted."}, "gone", "Halfdesk restarted."),
        (
            {"status": "waiting_for_approval", "message": "Waiting for approval in Halfdesk: x"},
            "pending",
            None,
        ),
    ],
)
def test_check_statuses(body: dict, status: str, detail: str | None) -> None:
    outcome = outcome_from_check(check_result({"approvalId": GATE_ID, **body}))
    assert (outcome.status, outcome.detail) == (status, detail)


def test_check_without_json_is_not_guessed_from_words() -> None:
    outcome = outcome_from_check(check_result("It is not approved yet."))
    assert outcome.status == "unknown"
    assert outcome.note and "not approved yet" in outcome.note


def test_check_error() -> None:
    outcome = outcome_from_check(check_result("Halfdesk isn't running.", status="error"))
    assert outcome.status == "unknown"
    assert "Halfdesk isn't running." in (outcome.note or "")


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (ApprovalOutcome("approved", result={"paid": True}), 'Result: {"paid": true}'),
        (
            ApprovalOutcome("rejected", detail="Not now."),
            "Rejected in Halfdesk: “Buy the voice-over · Run 2”",
        ),
        (ApprovalOutcome("failed", detail="Card declined."), "Approved in Halfdesk, but it failed"),
        (
            ApprovalOutcome("gone", detail="Halfdesk restarted."),
            "Halfdesk no longer has the approval request",
        ),
        (ApprovalOutcome("pending"), "Still waiting for approval in Halfdesk"),
        (ApprovalOutcome("unknown"), "Check what happened with a read tool"),
    ],
)
def test_outcome_text(outcome: ApprovalOutcome, expected: str) -> None:
    pending = pending_approval_from(tool_message(WAIT))
    assert pending is not None
    assert expected in outcome_text(pending, outcome)


def test_pending_text_tells_the_model_not_to_repeat_and_how_to_check() -> None:
    pending = pending_approval_from(tool_message(WAIT))
    assert pending is not None
    message = outcome_text(pending, ApprovalOutcome("pending"))
    assert "Don't call the tool again" in message
    assert "approvals_check" in message


def test_outcome_message_replaces_in_place() -> None:
    original = tool_message(WAIT)
    pending = pending_approval_from(original)
    assert pending is not None
    replaced = outcome_message(original, pending, ApprovalOutcome("approved", result={"paid": True}))
    assert (replaced.id, replaced.tool_call_id, replaced.name) == ("msg-1", "call_1", "actions_run")
    assert replaced.artifact == {"structured_content": {"paid": True}}
    assert replaced.response_metadata[METADATA_KEY] == {"approval_id": GATE_ID, "status": "approved"}
    # A rewritten message is never treated as a wait again.
    assert pending_approval_from(replaced) is None
