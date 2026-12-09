from __future__ import annotations

import pytest
from langchain_core.messages import ToolMessage

from langchain_halfdesk.approvals import (
    METADATA_KEY,
    ApprovalOutcome,
    normalize_status,
    outcome_from_status_result,
    outcome_message,
    outcome_text,
    pending_approval_from,
)

WAIT_STRUCTURED = {
    "status": "waiting_for_approval",
    "approval_id": "apr-7",
    "kind": "spending",
    "suite_id": "books",
    "title": "Pay inv-12",
}


def tool_message(content: object, structured: dict | None = None, **kwargs: object) -> ToolMessage:
    artifact = {"structured_content": structured} if structured is not None else None
    defaults = {"tool_call_id": "call_1", "name": "run_action", "id": "msg-1"}
    defaults.update(kwargs)
    return ToolMessage(content=content, artifact=artifact, **defaults)  # type: ignore[arg-type]


def test_reads_a_structured_wait() -> None:
    pending = pending_approval_from(
        tool_message("Waiting for approval in Halfdesk: Pay inv-12.", WAIT_STRUCTURED)
    )
    assert pending is not None
    assert pending.to_payload() == {
        "approval_id": "apr-7",
        "tool_name": "run_action",
        "tool_call_id": "call_1",
        "title": "Pay inv-12",
        "kind": "spending",
        "suite_id": "books",
        "message": "Waiting for approval in Halfdesk: Pay inv-12.",
    }
    assert pending.message_id == "msg-1"


def test_reads_a_text_only_wait_from_content_blocks() -> None:
    pending = pending_approval_from(
        tool_message([{"type": "text", "text": "Waiting for approval in Halfdesk."}])
    )
    assert pending is not None
    assert pending.approval_id is None


def test_pending_status_with_an_approval_id_counts_as_a_wait() -> None:
    assert (
        pending_approval_from(tool_message("Queued.", {"status": "pending", "approval_id": "apr-2"}))
        is not None
    )


@pytest.mark.parametrize(
    "message",
    [
        tool_message("Done: send_reminder on inv-12.", {"status": "done"}),
        tool_message("Waiting for approval in Halfdesk.", status="error"),
        tool_message("Pending.", {"status": "pending"}),  # a plain pending status, with no approval id
        tool_message(
            "Waiting for approval in Halfdesk.", response_metadata={METADATA_KEY: {"status": "pending"}}
        ),
        "not a message",
    ],
)
def test_ignores_everything_else(message: object) -> None:
    assert pending_approval_from(message) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("approved", "approved"),
        ("Declined", "declined"),
        ("rejected", "declined"),
        ("expired", "expired"),
        ("waiting_for_approval", "pending"),
        ("pending", "pending"),
        ("something-new", "unknown"),
        (None, "unknown"),
    ],
)
def test_normalize_status(value: object, expected: str) -> None:
    assert normalize_status(value) == expected


def test_status_result_approved_keeps_the_action_result() -> None:
    outcome = outcome_from_status_result(
        tool_message(
            "Approved. inv-12 is paid.",
            {
                "approval_id": "apr-7",
                "status": "approved",
                "result": {"record_id": "inv-12", "status": "paid"},
            },
            name="get_approval",
        )
    )
    assert outcome.status == "approved"
    assert outcome.structured == {"record_id": "inv-12", "status": "paid"}
    assert outcome.text == "Approved. inv-12 is paid."


def test_status_result_without_structured_content_is_not_guessed_from_words() -> None:
    outcome = outcome_from_status_result(tool_message("It is not approved yet.", name="get_approval"))
    assert outcome.status == "unknown"
    assert outcome.note and "not approved yet" in outcome.note


def test_status_result_error() -> None:
    outcome = outcome_from_status_result(tool_message("Halfdesk isn't running.", status="error"))
    assert outcome.status == "unknown"
    assert "Halfdesk isn't running." in (outcome.note or "")


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (
            ApprovalOutcome("approved", text="inv-12 is paid."),
            "Approved in Halfdesk: 'Pay inv-12' (approval apr-7)",
        ),
        (ApprovalOutcome("declined"), "Declined in Halfdesk"),
        (ApprovalOutcome("expired"), "expired or was cancelled"),
        (ApprovalOutcome("pending"), "Still waiting for approval in Halfdesk"),
        (ApprovalOutcome("unknown"), "Check what happened with a read tool"),
    ],
)
def test_outcome_text(outcome: ApprovalOutcome, expected: str) -> None:
    pending = pending_approval_from(tool_message("Waiting for approval in Halfdesk.", WAIT_STRUCTURED))
    assert pending is not None
    assert expected in outcome_text(pending, outcome)


def test_pending_text_tells_the_model_not_to_repeat_and_how_to_check() -> None:
    pending = pending_approval_from(tool_message("Waiting for approval in Halfdesk.", WAIT_STRUCTURED))
    assert pending is not None
    text = outcome_text(pending, ApprovalOutcome("pending"))
    assert "Don't call the tool again" in text
    assert "get_approval" in text


def test_outcome_message_replaces_in_place() -> None:
    original = tool_message("Waiting for approval in Halfdesk.", WAIT_STRUCTURED)
    pending = pending_approval_from(original)
    assert pending is not None
    replaced = outcome_message(original, pending, ApprovalOutcome("approved", structured={"status": "paid"}))
    assert (replaced.id, replaced.tool_call_id, replaced.name) == ("msg-1", "call_1", "run_action")
    assert replaced.artifact == {"structured_content": {"status": "paid"}}
    assert replaced.response_metadata[METADATA_KEY] == {"approval_id": "apr-7", "status": "approved"}
    # A rewritten message is never treated as a wait again.
    assert pending_approval_from(replaced) is None
