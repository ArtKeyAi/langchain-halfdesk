"""How langchain-halfdesk starts the Halfdesk MCP server.

Halfdesk's MCP server is the npm package ``halfdesk-mcp``. It runs on the
person's own computer, speaks MCP over stdio, and talks to the Halfdesk
desktop app, which must be installed and running.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Final

from fastmcp.client.transports import StdioTransport

HALFDESK_MCP_PACKAGE: Final = "halfdesk-mcp"
"""The npm package that serves Halfdesk over MCP."""

HALFDESK_MCP_VERSION: Final = "0.1.0"
"""The ``halfdesk-mcp`` release this version of langchain-halfdesk was tested with.

It is pinned on purpose: ``npx -y halfdesk-mcp@latest`` would run whatever was
published last, without review. Pass ``version=`` to use another release.
"""

ENV_PREFIX: Final = "HALFDESK_"
"""Variables with this prefix are passed on to the server process.

The MCP SDK starts stdio servers with a minimal environment (``PATH``, the
home and temp folders, and so on), so anything else has to be passed on
explicitly.
"""

_EXACT_VERSION = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")


def _check_version(version: str) -> str:
    if not isinstance(version, str) or not _EXACT_VERSION.match(version):
        raise ValueError(
            f"version must be an exact halfdesk-mcp release such as {HALFDESK_MCP_VERSION!r}, "
            f"not {version!r}. Tags and ranges like 'latest' or '^0.1' are refused so the "
            "server you run is the one you chose."
        )
    return version


def halfdesk_mcp_transport(
    *,
    version: str = HALFDESK_MCP_VERSION,
    command: str = "npx",
    args: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
    keep_alive: bool = True,
) -> StdioTransport:
    """Build the stdio transport that starts Halfdesk's MCP server.

    By default this runs ``npx -y halfdesk-mcp@<version>``, which needs Node.js
    on ``PATH``. On Windows the MCP SDK resolves ``npx`` to ``npx.cmd``.

    Args:
        version: Exact ``halfdesk-mcp`` release to run. Ignored when ``args``
            is given.
        command: Program to start. Change it together with ``args`` to run a
            local build, for example ``command="node"`` and
            ``args=["/path/to/halfdesk-mcp/dist/index.js"]``.
        args: Arguments for ``command``. Defaults to
            ``["-y", "halfdesk-mcp@<version>"]``.
        env: Extra environment variables for the server. They are added to
            every ``HALFDESK_*`` variable already set in this process.
        cwd: Working directory for the server process.
        keep_alive: Keep the server process running between connections. The
            toolkit closes it when its ``async with`` block ends.

    Returns:
        A FastMCP ``StdioTransport`` to pass to ``MCPAdapter`` or
        ``HalfdeskToolkit(target=...)``.
    """
    if args is None:
        args = ["-y", f"{HALFDESK_MCP_PACKAGE}@{_check_version(version)}"]
    child_env = {key: value for key, value in os.environ.items() if key.startswith(ENV_PREFIX)}
    child_env.update(env or {})
    return StdioTransport(
        command=command,
        args=list(args),
        env=child_env or None,
        cwd=cwd,
        keep_alive=keep_alive,
    )


__all__ = [
    "ENV_PREFIX",
    "HALFDESK_MCP_PACKAGE",
    "HALFDESK_MCP_VERSION",
    "halfdesk_mcp_transport",
]
