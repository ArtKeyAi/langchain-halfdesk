"""Offline test helpers: a fake Halfdesk MCP server and a scripted chat model.

The fake server runs in-process (FastMCP's in-memory transport), so tests start
no Node.js process and need no Halfdesk app. It follows ``halfdesk-mcp``'s
contract (README "Approvals"): every result is one text item holding JSON,
read tools carry ``readOnlyHint``, and an action that needs a click in Halfdesk
answers ``{"status": "waiting_for_approval", "approvalId": ...}``, which
``approvals_check`` reports on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from fastmcp import Context, FastMCP
from fastmcp.tools import ToolResult
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from mcp.types import TextContent
from pydantic import BaseModel, Field

READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
CHANGES = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False}
DESTRUCTIVE = {
    "readOnlyHint": False,
    "destructiveHint": True,
    "idempotentHint": False,
    "openWorldHint": False,
}

ROWS = {
    "k2m9x7qa": {
        "invoices": [
            {"id": "inv-12", "title": "Invoice 12, Acme Ltd", "amount": 480, "status": "unpaid"},
            {"id": "inv-13", "title": "Invoice 13, Birch & Co", "amount": 95, "status": "paid"},
        ]
    }
}

# Actions whose step waits at a money gate in Halfdesk.
PAID_ACTIONS = {"pay_invoice"}


def json_result(value: Any, *, is_error: bool = False) -> ToolResult:
    text = value if isinstance(value, str) else json.dumps(value)
    return ToolResult(content=[TextContent(type="text", text=text)], is_error=is_error)


def wait(approval_id: str, what: str, why: str) -> dict[str, Any]:
    return {
        "status": "waiting_for_approval",
        "approvalId": approval_id,
        "where": "halfdesk",
        "what": what,
        "message": f"Waiting for approval in Halfdesk: {why}",
    }


@dataclass
class FakeHalfdesk:
    """State behind the fake server; tests settle approvals directly."""

    approvals: dict[str, dict[str, Any]] = field(default_factory=dict)
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    elicited: list[str] = field(default_factory=list)
    runs: int = 0
    # Send waits as plain text, with no JSON.
    plain_text_waits: bool = False
    # Make approvals_check fail.
    check_fails: bool = False

    def settle(self, approval_id: str, status: str, **extra: Any) -> None:
        self.approvals[approval_id] = {**self.approvals[approval_id], "status": status, **extra}

    def approve(self, approval_id: str, result: Any = None) -> None:
        self.settle(approval_id, "approved", **({"result": result} if result is not None else {}))

    def calls_to(self, name: str) -> list[dict[str, Any]]:
        return [args for called, args in self.calls if called == name]

    def _new_wait(self, approval_id: str, what: str, why: str) -> dict[str, Any]:
        self.approvals[approval_id] = {"status": "waiting_for_approval", "what": what}
        return wait(approval_id, what, why)


class Approve(BaseModel):
    """Halfdesk's question form: one boolean."""

    approve: bool = False


def build_server(state: FakeHalfdesk) -> FastMCP:
    server = FastMCP("halfdesk")

    @server.tool(annotations=READ_ONLY)
    def suites_list() -> ToolResult:
        """Lists your AI Suites."""
        state.calls.append(("suites_list", {}))
        return json_result({"suites": [{"id": "k2m9x7qa", "name": "Books"}]})

    @server.tool(annotations=READ_ONLY)
    def records_list(suiteId: str, collection: str) -> ToolResult:  # noqa: N803 - the server's own argument names
        """Lists a collection's rows."""
        state.calls.append(("records_list", {"suiteId": suiteId, "collection": collection}))
        rows = ROWS.get(suiteId, {}).get(collection)
        if rows is None:
            return json_result(f"No collection {collection} in suite {suiteId}.", is_error=True)
        return json_result({"rows": rows})

    @server.tool(annotations=DESTRUCTIVE)
    def records_delete(suiteId: str, collection: str, id: str) -> ToolResult:  # noqa: A002, N803
        """Asks to delete a row. Always waits for a click in Halfdesk."""
        state.calls.append(("records_delete", {"suiteId": suiteId, "collection": collection, "id": id}))
        what = f"Delete {id} from {collection}"
        if state.plain_text_waits:
            return json_result(f"Waiting for approval in Halfdesk: {what}.")
        return json_result(state._new_wait(f"ask:{id}", what, "deleting always needs a click in Halfdesk."))

    @server.tool(annotations=CHANGES)
    def actions_run(suiteId: str, action: str, input: dict[str, Any] | None = None) -> ToolResult:  # noqa: A002, N803
        """Runs an action."""
        state.calls.append(("actions_run", {"suiteId": suiteId, "action": action, "input": input}))
        state.runs += 1
        run_id = f"run{state.runs}"
        if action not in PAID_ACTIONS:
            return json_result({"status": "done", "runId": run_id})
        return json_result(
            state._new_wait(
                f"gate:{run_id}:action:pay#1",
                f"Pay {(input or {}).get('invoice', 'an invoice')} · Run {state.runs}",
                "spending money always needs a click in Halfdesk.",
            )
        )

    @server.tool(annotations=CHANGES)
    def suites_review(suiteId: str, reviewId: str, decision: str) -> ToolResult:  # noqa: N803
        """Keeps or discards a change."""
        state.calls.append(
            ("suites_review", {"suiteId": suiteId, "reviewId": reviewId, "decision": decision})
        )
        if decision != "keep":
            return json_result({"status": "discarded", "reviewId": reviewId})
        safety = state._new_wait(
            f"safety:{suiteId}",
            "New MCP server for Books",
            "changes to a suite's MCP servers need a click in Halfdesk.",
        )
        return json_result({"status": "kept", "review": {"id": reviewId}, "safetyWaiting": safety})

    @server.tool(annotations=CHANGES)
    async def runs_decide(runId: str, stepId: str, decision: str, ctx: Context) -> ToolResult:  # noqa: N803
        """Approves or rejects a gate a run waits at."""
        state.calls.append(("runs_decide", {"runId": runId, "stepId": stepId, "decision": decision}))
        if decision == "approve":
            answer = await ctx.elicit(f"Approve “Publish the post” in run {runId}?", response_type=Approve)
            state.elicited.append(answer.action)
            if answer.action != "accept" or not answer.data.approve:
                return json_result(
                    {"status": "not_approved", "message": "You said no in your agent. Nothing changed."}
                )
        return json_result({"status": "decided", "runId": runId, "stepId": stepId, "decision": decision})

    @server.tool(annotations=READ_ONLY)
    def approvals_check(approvalId: str, waitSeconds: int = 0) -> ToolResult:  # noqa: N803
        """Checks something that waits for a click in Halfdesk."""
        state.checks.append({"approvalId": approvalId, "waitSeconds": waitSeconds})
        state.calls.append(("approvals_check", {"approvalId": approvalId, "waitSeconds": waitSeconds}))
        if state.check_fails:
            return json_result("Halfdesk isn't running.", is_error=True)
        approval = state.approvals.get(approvalId)
        if approval is None:
            return json_result({"status": "gone", "approvalId": approvalId, "message": "Halfdesk restarted."})
        body = {"approvalId": approvalId, **approval}
        return json_result(body)

    return server


def tool_call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


PAY_CALL = tool_call(
    "actions_run",
    {"suiteId": "k2m9x7qa", "action": "pay_invoice", "input": {"invoice": "inv-12"}},
    "call_pay",
)
PAY_ID = "gate:run1:action:pay#1"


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
