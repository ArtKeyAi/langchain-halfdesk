"""The fake Halfdesk server over stdio, standing in for `npx -y halfdesk-mcp@<version>`."""

from __future__ import annotations

import os

from fastmcp.tools import ToolResult
from halfdesk_testkit import READ_ONLY, FakeHalfdesk, build_server, text_result

server = build_server(FakeHalfdesk())


@server.tool(annotations=READ_ONLY)
def environment() -> ToolResult:
    """Report which variables the server process received."""
    seen = {key: os.environ.get(key) for key in ("HALFDESK_PROFILE", "SECRET_FOR_SOMETHING_ELSE")}
    return text_result(f"pid {os.getpid()}", {"env": seen, "pid": os.getpid()})


if __name__ == "__main__":
    server.run(transport="stdio", show_banner=False)
