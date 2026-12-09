from __future__ import annotations

import json

import pytest
from halfdesk_testkit import FakeHalfdesk, build_server
from langchain_core.messages import ToolMessage

from langchain_halfdesk import HalfdeskToolkit, is_read_only

ALL_TOOLS = {
    "suites_list",
    "records_list",
    "records_delete",
    "actions_run",
    "suites_review",
    "runs_decide",
    "approvals_check",
}


async def test_loads_every_tool(toolkit: HalfdeskToolkit) -> None:
    assert {tool.name for tool in toolkit.get_tools()} == ALL_TOOLS
    assert toolkit.tool_names == ALL_TOOLS


def test_get_tools_before_loading_says_what_to_do() -> None:
    with pytest.raises(RuntimeError, match="async with HalfdeskToolkit"):
        HalfdeskToolkit(target=build_server(FakeHalfdesk())).get_tools()


async def test_tool_results_reach_the_model_as_json_text(toolkit: HalfdeskToolkit) -> None:
    tool = toolkit.get_tool("records_list")
    assert tool is not None
    args = {"suiteId": "k2m9x7qa", "collection": "invoices"}
    result = await tool.ainvoke({"type": "tool_call", "id": "c1", "name": "records_list", "args": args})
    assert isinstance(result, ToolMessage)
    (block,) = result.content
    assert json.loads(block["text"])["rows"][0]["id"] == "inv-12"
    assert result.artifact is None  # halfdesk-mcp sends no structuredContent


async def test_server_errors_reach_the_model_as_error_messages(toolkit: HalfdeskToolkit) -> None:
    tool = toolkit.get_tool("records_list")
    assert tool is not None
    args = {"suiteId": "k2m9x7qa", "collection": "nope"}
    result = await tool.ainvoke({"type": "tool_call", "id": "c2", "name": "records_list", "args": args})
    assert result.status == "error"
    assert "No collection nope in suite k2m9x7qa." in str(result.content)


async def test_read_only_keeps_only_annotated_read_tools(halfdesk: FakeHalfdesk) -> None:
    async with HalfdeskToolkit(target=build_server(halfdesk), read_only=True) as toolkit:
        names = {tool.name for tool in toolkit.get_tools()}
        assert names == {"suites_list", "records_list", "approvals_check"}
        assert all(is_read_only(tool) for tool in toolkit.get_tools())
        # Dropped tools are still known, so the middleware can tell their results apart.
        assert toolkit.get_tool("actions_run") is not None


async def test_include_and_exclude(halfdesk: FakeHalfdesk) -> None:
    async with HalfdeskToolkit(
        target=build_server(halfdesk),
        include=["records_list", "actions_run", "records_delete"],
        exclude=["records_delete"],
    ) as toolkit:
        assert [tool.name for tool in toolkit.get_tools()] == ["records_list", "actions_run"]


async def test_load_without_context_manager(halfdesk: FakeHalfdesk) -> None:
    toolkit = HalfdeskToolkit(target=build_server(halfdesk))
    tools = await toolkit.load()
    assert {tool.name for tool in tools} == ALL_TOOLS
    assert await toolkit.load() == tools  # cached
    await toolkit.aclose()


def test_tool_metadata_marks_read_only_from_annotations() -> None:
    from langchain_core.tools import StructuredTool

    def noop() -> str:
        return ""

    plain = StructuredTool.from_function(noop, name="plain", description="d")
    marked = StructuredTool.from_function(
        noop,
        name="marked",
        description="d",
        metadata={"mcp": {"tool": {"annotations": {"read_only_hint": True}}}},
    )
    assert not is_read_only(plain)
    assert is_read_only(marked)


DECIDE = {
    "type": "tool_call",
    "id": "d1",
    "name": "runs_decide",
    "args": {"runId": "r1", "stepId": "s1", "decision": "approve"},
}


async def decide(toolkit: HalfdeskToolkit) -> dict:
    tool = toolkit.get_tool("runs_decide")
    assert tool is not None
    result = await tool.ainvoke(DECIDE)
    return json.loads(result.content[0]["text"])


async def test_halfdesk_questions_are_declined_without_ask_person(
    toolkit: HalfdeskToolkit, halfdesk: FakeHalfdesk
) -> None:
    assert (await decide(toolkit))["status"] == "not_approved"
    assert halfdesk.elicited == ["decline"]


@pytest.mark.parametrize("answer", [True, False])
async def test_ask_person_answers_halfdesk_questions(halfdesk: FakeHalfdesk, answer: bool) -> None:
    asked: list[str] = []

    def ask(message: str) -> bool:
        asked.append(message)
        return answer

    async with HalfdeskToolkit(target=build_server(halfdesk), ask_person=ask) as toolkit:
        status = (await decide(toolkit))["status"]
    assert status == ("decided" if answer else "not_approved")
    assert asked == ["Approve “Publish the post” in run r1?"]
    assert halfdesk.elicited == ["accept"]


async def test_async_ask_person(halfdesk: FakeHalfdesk) -> None:
    async def ask(message: str) -> bool:
        return True

    async with HalfdeskToolkit(target=build_server(halfdesk), ask_person=ask) as toolkit:
        assert (await decide(toolkit))["status"] == "decided"


async def test_a_failing_ask_person_is_a_no(halfdesk: FakeHalfdesk) -> None:
    def ask(message: str) -> bool:
        raise RuntimeError("no UI")

    async with HalfdeskToolkit(target=build_server(halfdesk), ask_person=ask) as toolkit:
        assert (await decide(toolkit))["status"] == "not_approved"
    assert halfdesk.elicited == ["decline"]


async def test_a_prebuilt_client_is_used_as_given(halfdesk: FakeHalfdesk) -> None:
    from fastmcp import Client

    client = Client(build_server(halfdesk))
    toolkit = HalfdeskToolkit(target=client, ask_person=lambda message: True)
    # MCPAdapter clones and arms a client with no handler; it isn't wrapped in ours.
    assert getattr(toolkit.adapter.client, "_elicitation_callback", None) is not None
    assert toolkit.adapter.client is not client
