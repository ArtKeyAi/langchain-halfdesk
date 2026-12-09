"""Offline test helpers: a fake Halfdesk MCP server and a scripted chat model.

The fake server runs in-process (FastMCP's in-memory transport), so tests start
no Node.js process and need no Halfdesk app. Its tools follow the shape
langchain-halfdesk expects from ``halfdesk-mcp``: read-only tools carry
``readOnlyHint``, and an action that needs approval answers "Waiting for
approval in Halfdesk" with an ``approval_id`` that ``get_approval`` reports on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from mcp.types import TextContent
from pydantic import Field

READ_ONLY = {"readOnlyHint": True, "destructiveHint": False}
CHANGES = {"readOnlyHint": False, "destructiveHint": False}
DESTRUCTIVE = {"readOnlyHint": False, "destructiveHint": True}

RECORDS = {
    "books": [
        {"id": "inv-12", "title": "Invoice 12, Acme Ltd", "amount": 480, "status": "unpaid"},
        {"id": "inv-13", "title": "Invoice 13, Birch & Co", "amount": 95, "status": "paid"},
    ]
}

# Actions that Halfdesk sends to the person for approval, with their kind.
NEEDS_APPROVAL = {"pay_invoice": "spending"}


def text_result(text: str, structured: dict[str, Any] | None = None, *, is_error: bool = False) -> ToolResult:
    return ToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content=structured,
        is_error=is_error,
    )


@dataclass
class FakeHalfdesk:
    """State behind the fake server; tests change approvals' status directly."""

    approvals: dict[str, dict[str, Any]] = field(default_factory=dict)
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    status_checks: int = 0
    # Set to send approval waits as text only, with no structured content.
    text_only_waits: bool = False
    # Set to make get_approval fail.
    status_tool_fails: bool = False

    def approve(self, approval_id: str = "apr-1") -> None:
        approval = self.approvals[approval_id]
        approval["status"] = "approved"
        approval["result"] = {"record_id": approval["record_id"], "status": "paid"}

    def decline(self, approval_id: str = "apr-1") -> None:
        self.approvals[approval_id]["status"] = "declined"

    def action_calls(self) -> list[dict[str, Any]]:
        return [args for name, args in self.calls if name == "run_action"]


def build_server(state: FakeHalfdesk) -> FastMCP:
    server = FastMCP("halfdesk")

    @server.tool(annotations=READ_ONLY)
    def list_suites() -> ToolResult:
        """List the suites in Halfdesk."""
        state.calls.append(("list_suites", {}))
        return text_result("1 suite: Books (books)", {"suites": [{"id": "books", "name": "Books"}]})

    @server.tool(annotations=READ_ONLY)
    def list_records(suite_id: str) -> ToolResult:
        """List a suite's records."""
        state.calls.append(("list_records", {"suite_id": suite_id}))
        records = RECORDS.get(suite_id)
        if records is None:
            return text_result(f"No suite called {suite_id}.", is_error=True)
        lines = [f"{r['id']}: {r['title']}, {r['amount']}, {r['status']}" for r in records]
        return text_result("\n".join(lines), {"records": records})

    @server.tool(annotations=CHANGES)
    def run_action(suite_id: str, action: str, record_id: str) -> ToolResult:
        """Run one of a suite's actions on a record."""
        state.calls.append(("run_action", {"suite_id": suite_id, "action": action, "record_id": record_id}))
        kind = NEEDS_APPROVAL.get(action)
        if kind is None:
            return text_result(f"Done: {action} on {record_id}.", {"status": "done", "record_id": record_id})
        approval_id = f"apr-{len(state.approvals) + 1}"
        title = f"Pay {record_id}"
        state.approvals[approval_id] = {"status": "pending", "record_id": record_id, "title": title}
        text = f"Waiting for approval in Halfdesk: {title}. The person approves or declines it in the app."
        if state.text_only_waits:
            return text_result(text)
        return text_result(
            text,
            {
                "status": "waiting_for_approval",
                "approval_id": approval_id,
                "kind": kind,
                "suite_id": suite_id,
                "title": title,
            },
        )

    @server.tool(annotations=READ_ONLY)
    def get_approval(approval_id: str) -> ToolResult:
        """Check an approval's status."""
        state.status_checks += 1
        state.calls.append(("get_approval", {"approval_id": approval_id}))
        if state.status_tool_fails:
            return text_result("Halfdesk isn't running.", is_error=True)
        approval = state.approvals.get(approval_id)
        if approval is None:
            return text_result(f"No approval {approval_id}.", is_error=True)
        structured: dict[str, Any] = {"approval_id": approval_id, "status": approval["status"]}
        if approval["status"] == "approved":
            structured["result"] = approval["result"]
            return text_result(f"Approved. {approval['record_id']} is paid.", structured)
        return text_result(f"Approval {approval_id} is {approval['status']}.", structured)

    @server.tool(annotations=DESTRUCTIVE)
    def delete_record(suite_id: str, record_id: str) -> ToolResult:
        """Delete a record."""
        state.calls.append(("delete_record", {"suite_id": suite_id, "record_id": record_id}))
        return text_result("Waiting for approval in Halfdesk.")

    return server


def tool_call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


PAY_CALL = tool_call(
    "run_action", {"suite_id": "books", "action": "pay_invoice", "record_id": "inv-12"}, "call_pay"
)


class ScriptedChatModel(BaseChatModel):
    """Returns the scripted messages in order and records what it was sent."""

    responses: list[AIMessage]
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.seen.append(list(messages))
        if len(self.seen) > len(self.responses):
            raise AssertionError(f"unexpected model call #{len(self.seen)}")
        return ChatResult(generations=[ChatGeneration(message=self.responses[len(self.seen) - 1])])

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self
