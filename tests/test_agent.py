"""End to end with create_agent: a scripted model and a fake Halfdesk MCP server."""

from __future__ import annotations

from typing import Any

import pytest
from halfdesk_testkit import PAY_CALL, FakeHalfdesk, ScriptedChatModel, build_server, tool_call
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_halfdesk import INTERRUPT_TYPE, HalfdeskApprovalMiddleware, HalfdeskToolkit
from langchain_halfdesk.approvals import text_of

USER = HumanMessage("Pay invoice 12 in my Books suite.")
CONFIG: Any = {"configurable": {"thread_id": "t-1"}}


def pay_then_answer() -> ScriptedChatModel:
    return ScriptedChatModel(
        responses=[AIMessage(content="", tool_calls=[PAY_CALL]), AIMessage(content="Invoice 12 is paid.")]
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


async def test_pauses_until_approved_then_gives_the_model_the_result(
    toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk
) -> None:
    model = pay_then_answer()
    agent = build(toolkit, model)

    result = await agent.ainvoke({"messages": [USER]}, CONFIG)
    (paused,) = result["__interrupt__"]
    assert paused.value["type"] == INTERRUPT_TYPE
    (approval,) = paused.value["approvals"]
    assert approval["approval_id"] == "apr-1"
    assert approval["kind"] == "spending"
    assert approval["tool_name"] == "run_action"
    assert len(model.seen) == 1  # the model hasn't seen the waiting result yet

    # The person hasn't decided yet: resuming checks once and pauses again.
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    assert result["__interrupt__"][0].value["approvals"][0]["approval_id"] == "apr-1"
    assert halfdesk.status_checks == 1

    halfdesk.approve("apr-1")
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    assert "__interrupt__" not in result
    assert result["messages"][-1].content == "Invoice 12 is paid."

    # The pay action ran once: resuming never repeats the Halfdesk call.
    assert len(halfdesk.action_calls()) == 1

    (outcome,) = tool_messages(result)
    assert outcome.tool_call_id == "call_pay"
    assert "Approved in Halfdesk: 'Pay inv-12' (approval apr-1)" in str(outcome.content)
    assert "inv-12 is paid." in str(outcome.content)
    assert outcome.artifact == {"structured_content": {"record_id": "inv-12", "status": "paid"}}

    # The model's second call saw the outcome, not the waiting message.
    second_call = model.seen[1]
    assert "Approved in Halfdesk" in str(second_call[-1].content)
    assert not any("Waiting for approval" in str(m.content) for m in second_call)


async def test_declined(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    model = ScriptedChatModel(
        responses=[AIMessage(content="", tool_calls=[PAY_CALL]), AIMessage(content="It was declined.")]
    )
    agent = build(toolkit, model)
    await agent.ainvoke({"messages": [USER]}, CONFIG)
    halfdesk.decline("apr-1")
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    assert "Declined in Halfdesk" in str(tool_messages(result)[0].content)
    assert result["messages"][-1].content == "It was declined."


async def test_resume_without_waiting(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    model = ScriptedChatModel(
        responses=[AIMessage(content="", tool_calls=[PAY_CALL]), AIMessage(content="It is waiting for you.")]
    )
    agent = build(toolkit, model)
    await agent.ainvoke({"messages": [USER]}, CONFIG)
    result = await agent.ainvoke(Command(resume={"wait": False}), CONFIG)
    text = str(tool_messages(result)[0].content)
    assert "Still waiting for approval in Halfdesk" in text
    assert "The person chose to go on without waiting." in text
    assert halfdesk.status_checks == 0
    assert result["messages"][-1].content == "It is waiting for you."


async def test_poll_mode_waits_in_process(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    middleware = HalfdeskApprovalMiddleware(toolkit, on_wait="poll", poll_interval=1, poll_timeout=60)
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 2:
            halfdesk.approve("apr-1")

    middleware._sleep = fake_sleep
    model = pay_then_answer()
    agent = create_agent(model, tools=toolkit.get_tools(), middleware=[middleware])  # no checkpointer needed

    result = await agent.ainvoke({"messages": [USER]})
    assert sleeps == [1, 1]
    assert halfdesk.status_checks == 3
    assert "Approved in Halfdesk" in str(tool_messages(result)[0].content)
    assert result["messages"][-1].content == "Invoice 12 is paid."


async def test_poll_mode_gives_up_after_the_timeout(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    middleware = HalfdeskApprovalMiddleware(toolkit, on_wait="poll", poll_interval=5, poll_timeout=10)
    now = [0.0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    middleware._sleep = fake_sleep
    middleware._clock = lambda: now[0]
    agent = create_agent(pay_then_answer(), tools=toolkit.get_tools(), middleware=[middleware])
    result = await agent.ainvoke({"messages": [USER]})
    text = str(tool_messages(result)[0].content)
    assert "Still waiting for approval in Halfdesk" in text
    assert "No decision within 10 seconds." in text
    assert halfdesk.status_checks == 3  # at 0, 5 and 10 seconds


async def test_return_mode_tells_the_model_without_waiting(
    toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk
) -> None:
    model = pay_then_answer()
    agent = build(toolkit, model, on_wait="return")
    result = await agent.ainvoke({"messages": [USER]})
    text = str(tool_messages(result)[0].content)
    assert "Still waiting for approval in Halfdesk: 'Pay inv-12' (approval apr-1)" in text
    assert "Don't call the tool again" in text
    assert halfdesk.status_checks == 0


async def test_results_that_need_no_approval_pass_through(
    toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk
) -> None:
    calls = [
        tool_call("list_records", {"suite_id": "books"}, "call_list"),
        tool_call(
            "run_action", {"suite_id": "books", "action": "send_reminder", "record_id": "inv-12"}, "call_rem"
        ),
    ]
    model = ScriptedChatModel(responses=[AIMessage(content="", tool_calls=calls), AIMessage(content="Sent.")])
    agent = build(toolkit, model)
    result = await agent.ainvoke({"messages": [USER]}, CONFIG)
    assert "__interrupt__" not in result
    listed, reminded = tool_messages(result)
    assert "inv-12: Invoice 12, Acme Ltd" in str(listed.content)
    assert text_of(reminded.content) == "Done: send_reminder on inv-12."
    assert halfdesk.status_checks == 0


async def test_one_pause_for_several_waits(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    second = tool_call(
        "run_action", {"suite_id": "books", "action": "pay_invoice", "record_id": "inv-13"}, "call_2"
    )
    model = ScriptedChatModel(
        responses=[
            AIMessage(content="", tool_calls=[PAY_CALL, second]),
            AIMessage(content="One paid, one declined."),
        ]
    )
    agent = build(toolkit, model)
    result = await agent.ainvoke({"messages": [USER]}, CONFIG)
    assert [a["approval_id"] for a in result["__interrupt__"][0].value["approvals"]] == ["apr-1", "apr-2"]

    halfdesk.approve("apr-1")
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    # Only the undecided one is still asked about.
    assert [a["approval_id"] for a in result["__interrupt__"][0].value["approvals"]] == ["apr-2"]

    halfdesk.decline("apr-2")
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    first, other = tool_messages(result)
    assert "Approved in Halfdesk" in str(first.content)
    assert "Declined in Halfdesk" in str(other.content)
    assert len(halfdesk.action_calls()) == 2


async def test_text_only_wait_without_an_id(toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk) -> None:
    halfdesk.text_only_waits = True
    model = pay_then_answer()
    agent = build(toolkit, model)
    result = await agent.ainvoke({"messages": [USER]}, CONFIG)
    assert result["__interrupt__"][0].value["approvals"][0]["approval_id"] is None
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    text = str(tool_messages(result)[0].content)
    assert "Check what happened with a read tool" in text
    assert "didn't send an approval id" in text
    assert halfdesk.status_checks == 0


async def test_failed_status_check_is_reported_not_raised(
    toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk
) -> None:
    halfdesk.status_tool_fails = True
    agent = build(toolkit, pay_then_answer())
    await agent.ainvoke({"messages": [USER]}, CONFIG)
    result = await agent.ainvoke(Command(resume=True), CONFIG)
    text = str(tool_messages(result)[0].content)
    assert "Check what happened with a read tool" in text
    assert "Halfdesk isn't running." in text


async def test_other_tools_results_are_left_alone(halfdesk: FakeHalfdesk) -> None:
    from langchain_core.tools import tool

    @tool
    def other_waiting_tool() -> str:
        """Not a Halfdesk tool."""
        return "Waiting for approval in Halfdesk."

    async with HalfdeskToolkit(target=build_server(halfdesk)) as toolkit:
        model = ScriptedChatModel(
            responses=[
                AIMessage(content="", tool_calls=[tool_call("other_waiting_tool", {}, "c1")]),
                AIMessage(content="ok"),
            ]
        )
        agent = create_agent(
            model,
            tools=[*toolkit.get_tools(), other_waiting_tool],
            middleware=[HalfdeskApprovalMiddleware(toolkit)],
            checkpointer=InMemorySaver(),
        )
        result = await agent.ainvoke({"messages": [USER]}, CONFIG)
        assert "__interrupt__" not in result
        assert text_of(tool_messages(result)[0].content) == "Waiting for approval in Halfdesk."


def test_sync_runs_explain_that_halfdesk_tools_are_async() -> None:
    middleware = HalfdeskApprovalMiddleware()
    waiting = ToolMessage(
        content="Waiting for approval in Halfdesk.", tool_call_id="c1", name="run_action", id="m1"
    )
    state: Any = {"messages": [USER, AIMessage(content="", tool_calls=[PAY_CALL]), waiting]}
    with pytest.raises(RuntimeError, match="ainvoke"):
        middleware.before_model(state, None)  # type: ignore[arg-type]

    update = HalfdeskApprovalMiddleware(on_wait="return").before_model(state, None)  # type: ignore[arg-type]
    assert update is not None
    assert "Still waiting for approval in Halfdesk" in str(update["messages"][0].content)
    assert HalfdeskApprovalMiddleware().before_model({"messages": [USER]}, None) is None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [{"on_wait": "later"}, {"poll_interval": 0}, {"poll_timeout": -1}],
)
def test_rejects_bad_options(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        HalfdeskApprovalMiddleware(**kwargs)
