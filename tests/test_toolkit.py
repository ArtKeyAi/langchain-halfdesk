from __future__ import annotations

import pytest
from halfdesk_testkit import FakeHalfdesk, build_server
from langchain_core.messages import ToolMessage

from langchain_halfdesk import HalfdeskToolkit, is_read_only

ALL_TOOLS = {"list_suites", "list_records", "run_action", "get_approval", "delete_record"}


async def test_loads_every_tool(toolkit: HalfdeskToolkit) -> None:
    assert {tool.name for tool in toolkit.get_tools()} == ALL_TOOLS
    assert toolkit.tool_names == ALL_TOOLS


def test_get_tools_before_loading_says_what_to_do() -> None:
    with pytest.raises(RuntimeError, match="async with HalfdeskToolkit"):
        HalfdeskToolkit(target=build_server(FakeHalfdesk())).get_tools()


async def test_tool_results_keep_text_and_structured_content(toolkit: HalfdeskToolkit) -> None:
    tool = toolkit.get_tool("list_records")
    assert tool is not None
    result = await tool.ainvoke(
        {"type": "tool_call", "id": "c1", "name": "list_records", "args": {"suite_id": "books"}}
    )
    assert isinstance(result, ToolMessage)
    assert "inv-12: Invoice 12, Acme Ltd" in str(result.content)
    assert result.artifact["structured_content"]["records"][0]["id"] == "inv-12"


async def test_server_errors_reach_the_model_as_error_messages(toolkit: HalfdeskToolkit) -> None:
    tool = toolkit.get_tool("list_records")
    assert tool is not None
    result = await tool.ainvoke(
        {"type": "tool_call", "id": "c2", "name": "list_records", "args": {"suite_id": "x"}}
    )
    assert result.status == "error"
    assert "No suite called x." in str(result.content)


async def test_read_only_keeps_only_annotated_read_tools(halfdesk: FakeHalfdesk) -> None:
    async with HalfdeskToolkit(target=build_server(halfdesk), read_only=True) as toolkit:
        names = {tool.name for tool in toolkit.get_tools()}
        assert names == {"list_suites", "list_records", "get_approval"}
        assert all(is_read_only(tool) for tool in toolkit.get_tools())
        # Dropped tools are still known, so the middleware can tell their results apart.
        assert toolkit.get_tool("run_action") is not None


async def test_include_and_exclude(halfdesk: FakeHalfdesk) -> None:
    async with HalfdeskToolkit(
        target=build_server(halfdesk),
        include=["list_records", "run_action", "delete_record"],
        exclude=["delete_record"],
    ) as toolkit:
        assert [tool.name for tool in toolkit.get_tools()] == ["list_records", "run_action"]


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
