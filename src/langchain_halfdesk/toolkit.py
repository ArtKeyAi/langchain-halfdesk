"""LangChain tools for the suites in a person's Halfdesk app."""

from __future__ import annotations

import asyncio
import inspect
import logging
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from types import TracebackType
from typing import Any

from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from langchain_core._api import LangChainBetaWarning
from langchain_core.tools import BaseTool, BaseToolkit
from mcp.types import ElicitRequestFormParams
from pydantic import ConfigDict, PrivateAttr

from .server import HALFDESK_MCP_VERSION, halfdesk_mcp_transport

with warnings.catch_warnings():
    # `langchain.mcp` warns once that it is in beta. This package pins the
    # versions it was tested with, so the warning is noise for its users.
    warnings.simplefilter("ignore", LangChainBetaWarning)
    from langchain.mcp import MCPAdapter

logger = logging.getLogger(__name__)

AskPerson = Callable[[str], bool | Awaitable[bool]]
"""Asks the person a yes/no question from Halfdesk and returns their answer."""

REQUEST_TIMEOUT_SECONDS = 300
"""Request limit for the client the toolkit builds (``approvals_check`` waits up to 100 seconds)."""

CONNECT_MODE = "legacy"
"""FastMCP connect mode: the initialize handshake, which Halfdesk's server (MCP TypeScript SDK 1.x) speaks."""


def is_read_only(tool: BaseTool) -> bool:
    """True when the MCP server marked the tool read-only (``readOnlyHint``)."""
    annotations = ((tool.metadata or {}).get("mcp") or {}).get("tool", {}).get("annotations") or {}
    return annotations.get("read_only_hint") is True


class HalfdeskToolkit(BaseToolkit):
    """Tools for reading and running the suites in a person's Halfdesk app.

    The toolkit starts Halfdesk's MCP server (``npx -y halfdesk-mcp@<version>``)
    with LangChain's ``MCPAdapter`` and returns its tools as LangChain tools.
    The Halfdesk desktop app must be installed and running on the same computer.

    Use it as an async context manager, which also stops the server process::

        async with HalfdeskToolkit() as toolkit:
            agent = create_agent(model, tools=toolkit.get_tools())
            await agent.ainvoke({"messages": [...]})

    Halfdesk keeps its own approvals:

    - Spending money, deleting, and changes to a suite's gates, keys, domains
      or MCP servers always wait for a click in the Halfdesk app. Add
      :class:`HalfdeskApprovalMiddleware` to pause the agent while that happens.
    - Before an agent approves an everyday gate (``runs_decide``), allows a
      permission prompt (``runs_answer``), keeps a suite change
      (``suites_review``) or undoes a run (``runs_undo``), Halfdesk asks the
      person through MCP elicitation. Pass ``ask_person`` to answer those
      questions, for example by asking in your app's UI. Without it, the
      toolkit says no, nothing changes, and the tool answers
      ``"status": "not_approved"``.

    Args:
        version: Exact ``halfdesk-mcp`` release to start.
        env: Extra environment variables for the server process.
        target: Anything ``MCPAdapter`` accepts, used instead of starting
            ``halfdesk-mcp`` with npx: a transport from
            :func:`halfdesk_mcp_transport`, a ``fastmcp.Client``, or an
            in-process server in tests.
        include: Only keep the tools with these names.
        exclude: Drop the tools with these names.
        read_only: Only keep the tools the server marks read-only. Tools with
            no annotation are dropped too.
        ask_person: Called with Halfdesk's question when it asks the person
            to confirm; return True to approve. Sync or async. Halfdesk waits
            about 110 seconds for the answer.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    version: str = HALFDESK_MCP_VERSION
    env: Mapping[str, str] | None = None
    target: Any = None
    include: Sequence[str] | None = None
    exclude: Sequence[str] | None = None
    read_only: bool = False
    ask_person: AskPerson | None = None

    _adapter: MCPAdapter | None = PrivateAttr(default=None)
    _tools: list[BaseTool] | None = PrivateAttr(default=None)
    _all_tools: list[BaseTool] | None = PrivateAttr(default=None)
    _entered: bool = PrivateAttr(default=False)

    @property
    def adapter(self) -> MCPAdapter:
        """The ``MCPAdapter`` behind the toolkit, created on first use."""
        if self._adapter is None:
            target = self.target
            if target is None:
                target = halfdesk_mcp_transport(version=self.version, env=self.env)
            if not isinstance(target, Client):
                # Our own client, so Halfdesk's questions reach `ask_person`.
                # langchain.mcp's default client only answers new-style
                # (InputRequiredResult) elicitation; Halfdesk asks the classic
                # way, which that client answers with an error. Halfdesk's
                # server speaks the initialize-handshake era, so connect that
                # way directly instead of probing for a newer one.
                target = Client(
                    target,
                    elicitation_handler=self._elicit,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                    mode=CONNECT_MODE,
                )
            self._adapter = MCPAdapter(target)
        return self._adapter

    async def load(self, *, refresh: bool = False) -> list[BaseTool]:
        """Ask the server for its tools and keep them for :meth:`get_tools`.

        Args:
            refresh: Ask the server again even if the tools are already loaded.
        """
        if self._tools is None or refresh:
            tools = await self.adapter.list_tools(cache_mode="refresh" if refresh else "use")
            self._all_tools = tools
            self._tools = [tool for tool in tools if self._keep(tool)]
        return list(self._tools)

    def get_tools(self) -> list[BaseTool]:
        """The Halfdesk tools, after ``async with`` or :meth:`load`."""
        if self._tools is None:
            raise RuntimeError(
                "Halfdesk tools are not loaded yet. Use `async with HalfdeskToolkit() as toolkit:` "
                "or `await toolkit.load()` first."
            )
        return list(self._tools)

    def get_tool(self, name: str) -> BaseTool | None:
        """A loaded Halfdesk tool by name, including ones the filters dropped."""
        for tool in self._all_tools or []:
            if tool.name == name:
                return tool
        return None

    @property
    def tool_names(self) -> frozenset[str]:
        """Names of every tool the server offers (empty until loaded)."""
        return frozenset(tool.name for tool in self._all_tools or [])

    async def _elicit(self, message: str, response_type: Any, params: Any, context: Any) -> ElicitResult[Any]:
        """Answer Halfdesk's yes/no question (a form with one boolean, ``approve``)."""
        schema = params.requested_schema if isinstance(params, ElicitRequestFormParams) else {}
        if self.ask_person is None or set((schema.get("properties") or {}).keys()) != {"approve"}:
            return ElicitResult(action="decline")
        ask = self.ask_person
        try:
            if inspect.iscoroutinefunction(ask):
                answer = await ask(message)
            else:
                # A plain function (input(), a dialog) runs off the event loop.
                answer = await asyncio.to_thread(ask, message)
                if inspect.isawaitable(answer):
                    answer = await answer
        except Exception as error:  # noqa: BLE001 - a failed question is a no
            logger.warning("ask_person failed (%s); telling Halfdesk no.", type(error).__name__)
            return ElicitResult(action="decline")
        return ElicitResult(action="accept", content={"approve": answer is True})

    def _keep(self, tool: BaseTool) -> bool:
        if self.include is not None and tool.name not in self.include:
            return False
        if self.exclude is not None and tool.name in self.exclude:
            return False
        if self.read_only and not is_read_only(tool):
            return False
        return True

    async def aclose(self) -> None:
        """Stop the server process. The loaded tools stop working."""
        if self._adapter is not None:
            await self._adapter.client.close()

    async def __aenter__(self) -> HalfdeskToolkit:
        await self.adapter.__aenter__()
        self._entered = True
        try:
            await self.load()
        except BaseException:
            await self.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._entered:
            self._entered = False
            try:
                await self.adapter.__aexit__(exc_type, exc_value, traceback)
            finally:
                await self.aclose()


__all__ = ["HalfdeskToolkit", "is_read_only"]
