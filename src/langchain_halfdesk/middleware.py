"""Pause a LangChain agent while Halfdesk waits for the person's approval.

When a Halfdesk tool answers ``"status": "waiting_for_approval"``, the action
has not run: the person approves or rejects it in the Halfdesk app.
``HalfdeskApprovalMiddleware`` notices that before the next model call and,
by default, pauses the run with a LangGraph ``interrupt()``. Resume it once the
person has decided, and the middleware checks the approval's status in
Halfdesk and gives the model the real outcome in place of the waiting result.

The pause happens in a node of its own, after the tool node has finished, so
resuming never repeats the Halfdesk call that asked for approval.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import interrupt

from .approvals import (
    APPROVAL_TOOL_NAME,
    MAX_WAIT_SECONDS,
    ApprovalOutcome,
    PendingApproval,
    outcome_from_check,
    outcome_message,
    pending_approval_from,
)

if TYPE_CHECKING:
    from langgraph.runtime import Runtime

    from .toolkit import HalfdeskToolkit

logger = logging.getLogger(__name__)

INTERRUPT_TYPE: Final = "halfdesk_approval"
"""``type`` of the interrupt payload, so an application can recognize it."""

OnWait = Literal["interrupt", "poll", "return"]


def wants_to_stop_waiting(answer: Any) -> bool:
    """True for a resume value that means "go on without waiting".

    ``Command(resume=True)`` (or any other value) means "check Halfdesk now".
    ``Command(resume={"wait": False})`` or ``Command(resume=False)`` stops
    waiting: the model is told the action still waits for approval.
    """
    if answer is False:
        return True
    return isinstance(answer, dict) and answer.get("wait") is False


def _trailing_tool_messages(messages: Sequence[AnyMessage]) -> list[ToolMessage]:
    """The tool results since the last AI message, in order."""
    trailing: list[ToolMessage] = []
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            trailing.append(message)
            continue
        if isinstance(message, AIMessage):
            break
    trailing.reverse()
    return trailing


class HalfdeskApprovalMiddleware(AgentMiddleware):
    """Turn Halfdesk's approval waits into a paused, resumable agent run.

    Use it with :class:`HalfdeskToolkit`, a checkpointer and a thread id::

        async with HalfdeskToolkit() as toolkit:
            agent = create_agent(
                model,
                tools=toolkit.get_tools(),
                middleware=[HalfdeskApprovalMiddleware(toolkit)],
                checkpointer=InMemorySaver(),
            )
            config = {"configurable": {"thread_id": "1"}}
            result = await agent.ainvoke({"messages": [...]}, config)
            if "__interrupt__" in result:
                # The person approves or rejects it in the Halfdesk app, then:
                result = await agent.ainvoke(Command(resume=True), config)

    The interrupt payload is ``{"type": "halfdesk_approval", "approvals": [...]}``,
    one entry per waiting call (see :meth:`PendingApproval.to_payload`). On
    resume the middleware asks Halfdesk for each approval's status with the
    read-only ``approvals_check`` tool. Approvals that are still pending pause
    the run again. Resume with ``{"wait": False}`` to go on without waiting.

    Args:
        toolkit: The loaded :class:`HalfdeskToolkit`. Used to find the
            ``approvals_check`` tool and to tell Halfdesk's results from other
            tools' results.
        approval_tool: The status tool to use instead of the toolkit's.
        approval_tool_name: Name of the status tool in the toolkit.
        on_wait: ``"interrupt"`` (default) pauses the run until it is resumed.
            ``"poll"`` waits in this process for up to ``poll_timeout``
            seconds, letting ``approvals_check`` hold each check open for up
            to 100 seconds; it needs no checkpointer. ``"return"`` does not wait: it tells the model the
            action is waiting for the person and must not be repeated.
        poll_interval: Seconds between quick checks in ``"poll"`` mode, used
            when several approvals wait or the server answers at once.
        poll_timeout: Seconds to wait in ``"poll"`` mode before going on.
        tool_names: Only watch the results of these tools. Defaults to the
            toolkit's tools, or to every tool when there is no toolkit.
    """

    def __init__(
        self,
        toolkit: HalfdeskToolkit | None = None,
        *,
        approval_tool: BaseTool | None = None,
        approval_tool_name: str = APPROVAL_TOOL_NAME,
        on_wait: OnWait = "interrupt",
        poll_interval: float = 2.0,
        poll_timeout: float = 300.0,
        tool_names: Iterable[str] | None = None,
    ) -> None:
        super().__init__()
        if on_wait not in ("interrupt", "poll", "return"):
            raise ValueError("on_wait must be 'interrupt', 'poll' or 'return'")
        if poll_interval <= 0 or poll_timeout < 0:
            raise ValueError("poll_interval must be positive and poll_timeout zero or more")
        self.toolkit = toolkit
        self.approval_tool_name = approval_tool_name
        self._approval_tool = approval_tool
        self.on_wait: OnWait = on_wait
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout
        self._tool_names = frozenset(tool_names) if tool_names is not None else None
        self._sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
        self._clock: Callable[[], float] = time.monotonic

    # ── Hooks ────────────────────────────────────────────────────────

    def before_model(self, state: AgentState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        waits = self._waits(state["messages"])
        if not waits:
            return None
        if self.on_wait == "return":
            return self._update([(message, pending, self._still_waiting()) for message, pending in waits])
        raise RuntimeError(
            "Halfdesk's MCP tools are async, so run the agent with ainvoke() or astream(). "
            "HalfdeskApprovalMiddleware(on_wait='return') also works with invoke()."
        )

    async def abefore_model(self, state: AgentState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        waits = self._waits(state["messages"])
        if not waits:
            return None
        if self.on_wait == "return":
            outcomes = {pending.tool_call_id: self._still_waiting() for _, pending in waits}
        elif self.on_wait == "poll":
            outcomes = await self._poll([pending for _, pending in waits])
        else:
            outcomes = await self._interrupt_until_settled([pending for _, pending in waits])
        return self._update(
            [(message, pending, outcomes[pending.tool_call_id]) for message, pending in waits]
        )

    # ── Finding waits ────────────────────────────────────────────────

    def _watched(self, message: ToolMessage) -> bool:
        if message.name == self.approval_tool_name:
            return False
        names = self._tool_names
        if names is None and self.toolkit is not None and self.toolkit.tool_names:
            names = self.toolkit.tool_names
        return names is None or message.name in names

    def _waits(self, messages: Sequence[AnyMessage]) -> list[tuple[ToolMessage, PendingApproval]]:
        waits: list[tuple[ToolMessage, PendingApproval]] = []
        for message in _trailing_tool_messages(messages):
            if not self._watched(message):
                continue
            pending = pending_approval_from(message)
            if pending is None:
                continue
            if message.id is None:
                logger.warning("Halfdesk approval wait without a message id; leaving it as it is.")
                continue
            waits.append((message, pending))
        return waits

    # ── Waiting ──────────────────────────────────────────────────────

    async def _interrupt_until_settled(self, waits: list[PendingApproval]) -> dict[str, ApprovalOutcome]:
        settled: dict[str, ApprovalOutcome] = {}
        remaining = list(waits)
        while remaining:
            # On resume LangGraph re-runs this node: earlier interrupt() calls
            # return their stored answers and the status checks run again with
            # fresh data, so a later approval settles in fewer rounds.
            answer = interrupt(
                {
                    "type": INTERRUPT_TYPE,
                    "approvals": [pending.to_payload() for pending in remaining],
                    "how_to_resume": (
                        "Approve or reject it in the Halfdesk app, then resume with "
                        "Command(resume=True). Resume with {'wait': False} to go on without waiting."
                    ),
                }
            )
            if wants_to_stop_waiting(answer):
                for pending in remaining:
                    settled[pending.tool_call_id] = self._still_waiting(
                        "The person chose to go on without waiting."
                    )
                break
            for pending, outcome in zip(remaining, await self._check_all(remaining), strict=True):
                if outcome.status != "pending":
                    settled[pending.tool_call_id] = outcome
            remaining = [pending for pending in remaining if pending.tool_call_id not in settled]
        return settled

    async def _poll(self, waits: list[PendingApproval]) -> dict[str, ApprovalOutcome]:
        settled: dict[str, ApprovalOutcome] = {}
        remaining = list(waits)
        deadline = self._clock() + self.poll_timeout
        while True:
            started = self._clock()
            # One approval: let approvals_check hold the call open until the
            # person decides (up to 100 seconds a call). Several: check each at
            # once and sleep between rounds.
            wait = int(min(MAX_WAIT_SECONDS, max(0.0, deadline - started))) if len(remaining) == 1 else 0
            for pending, outcome in zip(remaining, await self._check_all(remaining, wait), strict=True):
                if outcome.status != "pending":
                    settled[pending.tool_call_id] = outcome
            remaining = [pending for pending in remaining if pending.tool_call_id not in settled]
            if not remaining or self._clock() >= deadline:
                break
            if self._clock() - started < self.poll_interval:
                await self._sleep(self.poll_interval)
        for pending in remaining:
            settled[pending.tool_call_id] = self._still_waiting(
                f"No decision within {self.poll_timeout:g} seconds."
            )
        return settled

    async def _check_all(self, waits: list[PendingApproval], wait_seconds: int = 0) -> list[ApprovalOutcome]:
        return [await self._check(pending, wait_seconds) for pending in waits]

    async def _check(self, pending: PendingApproval, wait_seconds: int = 0) -> ApprovalOutcome:
        if not pending.approval_id:
            return ApprovalOutcome("unknown", note="Halfdesk didn't send an approval id to check.")
        tool = self._status_tool()
        if tool is None:
            return ApprovalOutcome(
                "unknown", note=f"The {self.approval_tool_name} tool isn't available to check it."
            )
        call = {
            "type": "tool_call",
            "id": f"halfdesk-approval-{uuid.uuid4().hex[:12]}",
            "name": tool.name,
            "args": {"approvalId": pending.approval_id, "waitSeconds": wait_seconds},
        }
        try:
            result = await tool.ainvoke(call)
        except Exception as error:  # noqa: BLE001 - reported to the model, not raised
            logger.warning(
                "Checking Halfdesk approval %s failed: %s", pending.approval_id, type(error).__name__
            )
            return ApprovalOutcome("unknown", note=f"Checking the approval failed ({type(error).__name__}).")
        if not isinstance(result, ToolMessage):
            return ApprovalOutcome("unknown", note="The status check returned no tool result.")
        return outcome_from_check(result)

    def _status_tool(self) -> BaseTool | None:
        if self._approval_tool is not None:
            return self._approval_tool
        if self.toolkit is not None:
            return self.toolkit.get_tool(self.approval_tool_name)
        return None

    @staticmethod
    def _still_waiting(note: str | None = None) -> ApprovalOutcome:
        return ApprovalOutcome("pending", note=note)

    @staticmethod
    def _update(changes: list[tuple[ToolMessage, PendingApproval, ApprovalOutcome]]) -> dict[str, Any]:
        # Same message ids, so the reducer replaces the waiting results in place.
        return {
            "messages": [outcome_message(message, pending, outcome) for message, pending, outcome in changes]
        }


__all__ = ["INTERRUPT_TYPE", "HalfdeskApprovalMiddleware", "OnWait", "wants_to_stop_waiting"]
