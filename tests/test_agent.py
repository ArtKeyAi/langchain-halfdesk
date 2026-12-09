"""End to end with create_agent: a scripted model and a fake Halfdesk MCP server."""

from __future__ import annotations

import json
from typing import Any

import pytest
from halfdesk_testkit import PAY_CALL, PAY_ID, FakeHalfdesk, ScriptedChatModel, build_server, tool_call
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_halfdesk import INTERRUPT_TYPE, HalfdeskApprovalMiddleware, HalfdeskToolkit
from langchain_halfdesk.approvals import text_of

USER = HumanMessage("Pay invoice 12 in my Books suite.")
CONFIG: Any = {"configurable": {"thread_id": "t-1"}}
PAID = {"runId": "run1", "status": "done", "outputs": {"paid": "inv-12"}}


def answer_after(*calls: dict[str, Any], final: str = "Done.") -> ScriptedChatModel:
    return ScriptedChatModel(
        responses=[AIMessage(content="", tool_calls=list(calls)), AIMessage(content=final)]
    )


def build(toolkit: HalfdeskToolkit, model: ScriptedChatModel, **middleware: Any) -> Any:
    checkpointer = None if middleware.get("on_wait") in ("poll", "return") else InMemorySaver()
    return create_agent(
        model,
        tools=toolkit.get_tools(),
        middleware=[HalfdeskApprovalMiddleware(toolkit, **middleware)],
        checkpointer=checkpointer,
    )


def tool_messages(result: dict[str, Any]) -> list[ToolMessage]:
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


def text(message: ToolMessage) -> str:
    return text_of(message.content)


async def test_pauses_until_approved_then_gives_the_model_the_result(
    toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk
) -> None:
    model = answer_after(PAY_CALL, final="Invoice 12 is paid.")
    agent = build(toolkit, model)

    result = await agent.ainvoke({"messages": [USER]}, CONFIG)
    (paused,) = result["__interrupt__"]
    assert paused.value["type"] == INTERRUPT_TYPE
    assert paused.value["approvals"] == [
        {
            "approval_id": PAY_ID,
            "kind": "gate",
            "what": "Pay inv-12 · Run 1",
            "message": "Waiting for approval in Halfdesk: spending money always needs a click in Halfdesk.",
            "tool_name": "actions_run",
            "tool_call_id": "call_pay",
        }
    ]
    assert len(model.seen) == 1  # the model hasn't seen the waiting result yet

    # The person hasn't decided yet: resuming checks once, at once, and pauses again.
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    assert result["__interrupt__"][0].value["approvals"][0]["approval_id"] == PAY_ID
    assert halfdesk.checks == [{"approvalId": PAY_ID, "waitSeconds": 0}]

    halfdesk.approve(PAY_ID, result=PAID)
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    assert "__interrupt__" not in result
    assert result["messages"][-1].content == "Invoice 12 is paid."

    # The pay action ran once: resuming never repeats the Halfdesk call.
    assert len(halfdesk.calls_to("actions_run")) == 1

    (outcome,) = tool_messages(result)
    assert outcome.tool_call_id == "call_pay"
    assert text(outcome).startswith(f"Approved in Halfdesk: “Pay inv-12 · Run 1” (approval {PAY_ID}).")
    assert json.dumps(PAID) in text(outcome)
    assert outcome.artifact == {"structured_content": PAID}

    # The model's second call saw the outcome, not the waiting result.
    second_call = model.seen[1]
    assert "Approved in Halfdesk" in str(second_call[-1].content)
    assert not any("waiting_for_approval" in str(m.content) for m in second_call)


@pytest.mark.parametrize(
    ("status", "extra", "expected"),
    [
        ("rejected", {"note": "Not this month."}, "Rejected in Halfdesk: “Pay inv-12 · Run 1”"),
        ("failed", {"error": "The card was declined."}, "Approved in Halfdesk, but it failed"),
    ],
)
async def test_rejected_and_failed(
    toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk, status: str, extra: dict[str, Any], expected: str
) -> None:
    agent = build(toolkit, answer_after(PAY_CALL))
    await agent.ainvoke({"messages": [USER]}, CONFIG)
    halfdesk.settle(PAY_ID, status, **extra)
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    message = text(tool_messages(result)[0])
    assert expected in message
    assert next(iter(extra.values())) in message


async def test_gone(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    agent = build(toolkit, answer_after(PAY_CALL))
    await agent.ainvoke({"messages": [USER]}, CONFIG)
    del halfdesk.approvals[PAY_ID]  # Halfdesk restarted and dropped it
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    message = text(tool_messages(result)[0])
    assert "Halfdesk no longer has the approval request" in message
    assert "Halfdesk restarted." in message


async def test_resume_without_waiting(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    agent = build(toolkit, answer_after(PAY_CALL, final="It waits for you in Halfdesk."))
    await agent.ainvoke({"messages": [USER]}, CONFIG)
    result = await agent.ainvoke(Command(resume={"wait": False}), CONFIG)
    message = text(tool_messages(result)[0])
    assert "Still waiting for approval in Halfdesk" in message
    assert "The person chose to go on without waiting." in message
    assert "approvals_check" in message
    assert halfdesk.checks == []
    assert result["messages"][-1].content == "It waits for you in Halfdesk."


async def test_poll_mode_lets_approvals_check_wait(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    middleware = HalfdeskApprovalMiddleware(toolkit, on_wait="poll", poll_interval=2, poll_timeout=250)
    now = [0.0]
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    middleware._sleep = fake_sleep
    middleware._clock = lambda: now[0]
    original_check = middleware._check

    async def timed_check(pending: Any, wait_seconds: int = 0) -> Any:
        outcome = await original_check(pending, wait_seconds)
        now[0] += wait_seconds  # the server held the call open this long
        if len(halfdesk.checks) == 2:
            halfdesk.approve(PAY_ID, result=PAID)
        return outcome

    middleware._check = timed_check  # type: ignore[method-assign]
    agent = create_agent(answer_after(PAY_CALL), tools=toolkit.get_tools(), middleware=[middleware])

    result = await agent.ainvoke({"messages": [USER]})  # no checkpointer needed
    assert [check["waitSeconds"] for check in halfdesk.checks] == [100, 100, 50]
    assert sleeps == []  # the server did the waiting
    assert "Approved in Halfdesk" in text(tool_messages(result)[0])


async def test_poll_mode_gives_up_after_the_timeout(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    middleware = HalfdeskApprovalMiddleware(toolkit, on_wait="poll", poll_interval=5, poll_timeout=10)
    now = [0.0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    middleware._sleep = fake_sleep
    middleware._clock = lambda: now[0]
    agent = create_agent(answer_after(PAY_CALL), tools=toolkit.get_tools(), middleware=[middleware])
    result = await agent.ainvoke({"messages": [USER]})
    message = text(tool_messages(result)[0])
    assert "Still waiting for approval in Halfdesk" in message
    assert "No decision within 10 seconds." in message
    # The fake answers at once, so the middleware sleeps between checks instead.
    assert [check["waitSeconds"] for check in halfdesk.checks] == [10, 5, 0]


async def test_return_mode_tells_the_model_without_waiting(
    toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk
) -> None:
    agent = build(toolkit, answer_after(PAY_CALL), on_wait="return")
    result = await agent.ainvoke({"messages": [USER]})
    message = text(tool_messages(result)[0])
    assert f"Still waiting for approval in Halfdesk: “Pay inv-12 · Run 1” (approval {PAY_ID})" in message
    assert "Don't call the tool again" in message
    assert halfdesk.checks == []


async def test_kept_change_with_a_safety_wait_keeps_the_review(
    toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk
) -> None:
    keep = tool_call(
        "suites_review", {"suiteId": "k2m9x7qa", "reviewId": "rv1", "decision": "keep"}, "call_keep"
    )
    agent = build(toolkit, answer_after(keep))
    result = await agent.ainvoke({"messages": [USER]}, CONFIG)
    (approval,) = result["__interrupt__"][0].value["approvals"]
    assert (approval["approval_id"], approval["kind"]) == ("safety:k2m9x7qa", "safety")

    halfdesk.approve("safety:k2m9x7qa")
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    message = text(tool_messages(result)[0])
    assert message.startswith('{"status": "kept"')  # the kept change is still there for the model
    assert "The safety part of this change: Approved in Halfdesk: “New MCP server for Books”" in message


async def test_results_that_need_no_approval_pass_through(
    toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk
) -> None:
    calls = [
        tool_call("records_list", {"suiteId": "k2m9x7qa", "collection": "invoices"}, "call_list"),
        tool_call("actions_run", {"suiteId": "k2m9x7qa", "action": "send_reminder"}, "call_rem"),
    ]
    agent = build(toolkit, answer_after(*calls))
    result = await agent.ainvoke({"messages": [USER]}, CONFIG)
    assert "__interrupt__" not in result
    listed, reminded = tool_messages(result)
    assert json.loads(text(listed))["rows"][0]["id"] == "inv-12"
    assert json.loads(text(reminded)) == {"status": "done", "runId": "run1"}
    assert halfdesk.checks == []


async def test_one_pause_for_several_waits(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    delete = tool_call(
        "records_delete", {"suiteId": "k2m9x7qa", "collection": "invoices", "id": "inv-13"}, "c2"
    )
    agent = build(toolkit, answer_after(PAY_CALL, delete))
    result = await agent.ainvoke({"messages": [USER]}, CONFIG)
    approvals = result["__interrupt__"][0].value["approvals"]
    assert [(a["approval_id"], a["kind"]) for a in approvals] == [(PAY_ID, "gate"), ("ask:inv-13", "ask")]

    halfdesk.approve(PAY_ID, result=PAID)
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    # Only the undecided one is still asked about.
    assert [a["approval_id"] for a in result["__interrupt__"][0].value["approvals"]] == ["ask:inv-13"]

    halfdesk.settle("ask:inv-13", "rejected")
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    first, second = tool_messages(result)
    assert "Approved in Halfdesk" in text(first)
    assert "Rejected in Halfdesk" in text(second)
    assert len(halfdesk.calls_to("actions_run")) == 1
    assert len(halfdesk.calls_to("records_delete")) == 1


async def test_plain_text_wait_without_an_id(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    halfdesk.plain_text_waits = True
    delete = tool_call(
        "records_delete", {"suiteId": "k2m9x7qa", "collection": "invoices", "id": "inv-13"}, "c1"
    )
    agent = build(toolkit, answer_after(delete))
    result = await agent.ainvoke({"messages": [USER]}, CONFIG)
    assert result["__interrupt__"][0].value["approvals"][0]["approval_id"] is None
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    message = text(tool_messages(result)[0])
    assert "Check what happened with a read tool" in message
    assert "didn't send an approval id" in message
    assert halfdesk.checks == []


async def test_failed_check_is_reported_not_raised(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    halfdesk.check_fails = True
    agent = build(toolkit, answer_after(PAY_CALL))
    await agent.ainvoke({"messages": [USER]}, CONFIG)
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    message = text(tool_messages(result)[0])
    assert "Check what happened with a read tool" in message
    assert "Halfdesk isn't running." in message


async def test_the_models_own_approvals_check_is_left_alone(
    toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk
) -> None:
    halfdesk.approvals["gate:run9:x"] = {"status": "waiting_for_approval", "what": "Old one"}
    check = tool_call("approvals_check", {"approvalId": "gate:run9:x"}, "c1")
    agent = build(toolkit, answer_after(check))
    result = await agent.ainvoke({"messages": [USER]}, CONFIG)
    assert "__interrupt__" not in result
    assert json.loads(text(tool_messages(result)[0]))["status"] == "waiting_for_approval"


async def test_other_tools_results_are_left_alone(halfdesk: FakeHalfdesk) -> None:
    from langchain_core.tools import tool

    @tool
    def other_waiting_tool() -> str:
        """Not a Halfdesk tool."""
        return json.dumps({"status": "waiting_for_approval", "approvalId": "gate:x:y"})

    async with HalfdeskToolkit(target=build_server(halfdesk)) as toolkit:
        agent = create_agent(
            answer_after(tool_call("other_waiting_tool", {}, "c1")),
            tools=[*toolkit.get_tools(), other_waiting_tool],
            middleware=[HalfdeskApprovalMiddleware(toolkit)],
            checkpointer=InMemorySaver(),
        )
        result = await agent.ainvoke({"messages": [USER]}, CONFIG)
        assert "__interrupt__" not in result


def test_sync_runs_explain_that_halfdesk_tools_are_async() -> None:
    middleware = HalfdeskApprovalMiddleware()
    waiting = ToolMessage(
        content=json.dumps({"status": "waiting_for_approval", "approvalId": PAY_ID, "what": "Pay"}),
        tool_call_id="c1",
        name="actions_run",
        id="m1",
    )
    state: Any = {"messages": [USER, AIMessage(content="", tool_calls=[PAY_CALL]), waiting]}
    with pytest.raises(RuntimeError, match="ainvoke"):
        middleware.before_model(state, None)  # type: ignore[arg-type]

    update = HalfdeskApprovalMiddleware(on_wait="return").before_model(state, None)  # type: ignore[arg-type]
    assert update is not None
    assert "Still waiting for approval in Halfdesk" in text(update["messages"][0])
    assert HalfdeskApprovalMiddleware().before_model({"messages": [USER]}, None) is None  # type: ignore[arg-type]


@pytest.mark.parametrize("kwargs", [{"on_wait": "later"}, {"poll_interval": 0}, {"poll_timeout": -1}])
def test_rejects_bad_options(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        HalfdeskApprovalMiddleware(**kwargs)
