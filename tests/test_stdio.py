"""The toolkit over a real stdio subprocess, the way it runs halfdesk-mcp."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from langchain_halfdesk import HalfdeskToolkit, halfdesk_mcp_transport

SERVER = Path(__file__).with_name("stdio_server.py")


async def test_starts_the_server_over_stdio_and_passes_only_halfdesk_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HALFDESK_PROFILE", "work")
    monkeypatch.setenv("SECRET_FOR_SOMETHING_ELSE", "do-not-pass")
    transport = halfdesk_mcp_transport(
        command=sys.executable, args=[str(SERVER)], env={"PYTHONPATH": str(SERVER.parent)}
    )
    async with HalfdeskToolkit(target=transport) as toolkit:
        assert {"records_list", "actions_run", "approvals_check", "environment"} <= toolkit.tool_names
        tool = toolkit.get_tool("environment")
        assert tool is not None
        first = await tool.ainvoke({"type": "tool_call", "id": "e1", "name": "environment", "args": {}})
        second = await tool.ainvoke({"type": "tool_call", "id": "e2", "name": "environment", "args": {}})
        reported = json.loads(first.content[0]["text"])
        assert reported["env"] == {"HALFDESK_PROFILE": "work", "SECRET_FOR_SOMETHING_ELSE": None}
        # One server process serves every call while the toolkit is open.
        assert json.loads(second.content[0]["text"])["pid"] == reported["pid"]
    assert not toolkit.adapter.client.is_connected()
