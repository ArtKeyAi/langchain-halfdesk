# langchain-halfdesk

[![PyPI](https://img.shields.io/pypi/v/langchain-halfdesk?color=3775a9)](https://pypi.org/project/langchain-halfdesk/)
[![CI](https://github.com/ArtKeyAi/langchain-halfdesk/actions/workflows/ci.yml/badge.svg)](https://github.com/ArtKeyAi/langchain-halfdesk/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)](https://www.python.org)

LangChain tools and middleware for [Halfdesk](https://halfdesk.io), the free, open-source desktop app that turns AI
workflows into AI Suites: apps with their own pages, records, actions and approvals, run by your own AI on your own
computer.

With this package a LangChain agent can read and change the suites in your Halfdesk app: records, runs, actions,
dashboards and the suites themselves. Halfdesk's approvals still apply, and the agent pauses cleanly while one waits
for you.

- **`HalfdeskToolkit`** starts Halfdesk's MCP server, [`halfdesk-mcp`](https://www.npmjs.com/package/halfdesk-mcp), at
  a pinned version through LangChain's `langchain.mcp`, and gives the agent its 30 tools. It also answers Halfdesk's
  "are you sure?" questions through a function you provide.
- **`HalfdeskApprovalMiddleware`** turns "waiting for approval in Halfdesk" results into a LangGraph interrupt. Resume
  the run after you decide in Halfdesk, and the model gets the real outcome. The action that asked for approval is
  never sent twice.

Full guide: **[halfdesk.io/docs/integrations/langchain](https://halfdesk.io/docs/integrations/langchain)**

## Requirements

- Python 3.11 or later.
- Node.js 18 or later, so `npx` can start `halfdesk-mcp`.
- The [Halfdesk app](https://halfdesk.io/download) on the same computer, with **Settings → Other agents → Let other
  agents control Halfdesk** turned on. It's off until you turn it on. If Halfdesk is closed, the server starts it in the
  tray.

## Install

```bash
pip install langchain-halfdesk
```

## Quickstart

```python
import asyncio

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_halfdesk import HalfdeskApprovalMiddleware, HalfdeskToolkit


def ask_person(question: str) -> bool:
    return input(f"{question} [y/N] ").strip().lower() == "y"


async def main() -> None:
    async with HalfdeskToolkit(ask_person=ask_person) as toolkit:
        agent = create_agent(
            "anthropic:claude-sonnet-5",
            tools=toolkit.get_tools(),
            middleware=[HalfdeskApprovalMiddleware(toolkit)],
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "books-1"}}

        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Pay the oldest unpaid invoice in my Books suite."}]},
            config,
        )
        while "__interrupt__" in result:
            for approval in result["__interrupt__"][0].value["approvals"]:
                print("Waiting for you in Halfdesk:", approval["what"] or approval["message"])
            input("Approve or reject it in Halfdesk, then press Enter.")
            result = await agent.ainvoke(Command(resume=True), config)

        print(result["messages"][-1].content)


asyncio.run(main())
```

The tools are async (as all `langchain.mcp` tools are), so run the agent with `ainvoke` or `astream`.

## Approvals

Halfdesk asks before risky work in two ways, and this package handles both.

### Always in Halfdesk: spending, deleting, safety changes

Spending money, deleting (a record, a file, a step that deletes), changes to a suite's gates, keys, domains or MCP
servers, and imports that bring scripts, MCP servers or keys never happen straight from an agent. The tool answers
with JSON like this, and the request waits in Halfdesk's waiting list:

```json
{"status": "waiting_for_approval", "approvalId": "gate:k2m9x7qa:action:pay#1", "where": "halfdesk",
 "what": "Buy the voice-over · Run 2", "message": "Waiting for approval in Halfdesk: …"}
```

`HalfdeskApprovalMiddleware` finds these results before each model call. Pick what it does with `on_wait`:

| `on_wait` | What happens | Needs |
| --- | --- | --- |
| `"interrupt"` (default) | The run pauses with an interrupt whose value is `{"type": "halfdesk_approval", "approvals": [...]}`. Resume with `Command(resume=True)` after deciding in Halfdesk. The middleware checks each approval with `approvals_check`; anything still undecided pauses the run again. Resume with `{"wait": False}` to go on without waiting. | A checkpointer and a `thread_id` |
| `"poll"` | Waits in the same process for up to `poll_timeout` seconds (default 300). `approvals_check` holds each check open for up to 100 seconds, so it answers as soon as you click. | Nothing extra |
| `"return"` | Doesn't wait. The model is told the action is waiting for you and not to repeat it. | Nothing extra |

Each entry in `approvals` has:
- `approval_id`, `what` and Halfdesk's `message`;
- `kind`, the id's prefix:
  - `gate`: a step that spends money or deletes;
  - `ask`: a record delete;
  - `review`: a suite change that deletes files;
  - `safety`: changed gates, keys, domains or MCP servers;
  - `import`: an import with scripts, MCP servers or keys;
- the `tool_name` and `tool_call_id` it came from.

Keeping a suite change with `suites_review` can succeed while its safety part waits (`safetyWaiting`). The middleware
pauses for that part too and keeps the kept change in the result.

Once settled, the middleware replaces the waiting result with the outcome:
- `approved`, with Halfdesk's result when it ran the action;
- `rejected`, with your note if you left one;
- `failed`, with the error;
- `gone`, for example after Halfdesk restarted.

The model reads what really happened. The middleware only asks Halfdesk for the status; it can't approve anything.
The pause happens in its own step after the tool has run, so resuming doesn't call the Halfdesk tool again.

### Asked in your app: everyday approvals

Before an agent approves an everyday gate (`runs_decide`), allows a run's permission prompt (`runs_answer`), keeps a
suite change (`suites_review`) or undoes a run (`runs_undo`), Halfdesk asks you through
[MCP elicitation](https://modelcontextprotocol.io/specification/2025-11-25/client/elicitation): a yes/no question.

Pass `ask_person` to answer it. It gets Halfdesk's question and returns `True` to approve. It can be a plain function
(it runs off the event loop) or an async one, and Halfdesk waits about 110 seconds for the answer. Without
`ask_person`, the toolkit says no: nothing changes, and the tool answers `"status": "not_approved"`.

Halfdesk asks the classic way (a server-initiated `elicitation/create` request). `langchain.mcp`'s own client only
answers the newer, interrupt-based kind, so with a bare `MCPAdapter` these four tools always come back `not_approved`.

## Options

```python
HalfdeskToolkit(
    version="0.1.0",  # exact halfdesk-mcp release; "latest" and ranges are refused
    ask_person=ask_person,  # answers Halfdesk's yes/no questions
    read_only=True,  # only the tools the server marks read-only
    include=["..."],  # or pick tools by name
    exclude=["..."],
    env={"HALFDESK_USER_DATA": "..."},  # extra variables for the server, here a test instance's data folder
)
```

To run another build of the server, such as a local checkout of `halfdesk-mcp`:

```python
from langchain_halfdesk import HalfdeskToolkit, halfdesk_mcp_transport

transport = halfdesk_mcp_transport(command="node", args=["/path/to/halfdesk-mcp.mjs"])
async with HalfdeskToolkit(target=transport) as toolkit:
    ...
```

`target` takes anything `langchain.mcp.MCPAdapter` accepts. A ready-made `fastmcp.Client` is used as it is, so
`ask_person` doesn't apply to it.

## What the server process gets

The MCP SDK starts stdio servers with a minimal environment (`PATH`, home and temp folders). This package adds only the
`HALFDESK_*` variables of your process and any `env` you pass, so keys such as `OPENAI_API_KEY` stay in your process.
The server version is pinned, never `@latest`. `halfdesk-mcp` talks to the Halfdesk app over a local named pipe or
Unix socket, never a network port. What the tools return goes to your agent's model provider, like any tool result.

## Troubleshooting

- **"Halfdesk isn't set up for other agents on this computer."** Turn on Settings → Other agents → Let other agents
  control Halfdesk, then open the toolkit again.
- **`npx` isn't found.** Install Node.js 18 or later and open a new terminal.
- **"Halfdesk's MCP tools are async"**. Use `ainvoke()` or `astream()`. `on_wait="return"` also works with `invoke()`.
- **A paused run can't be resumed.** Give `create_agent` a checkpointer and resume with the same `thread_id`, or use
  `on_wait="poll"`.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt   # .venv\Scripts\pip on Windows
.venv/bin/pytest
```

The tests use an in-process fake of the Halfdesk MCP server that follows `halfdesk-mcp`'s contract, so they need
neither Node.js nor the app.

## Links

- Guide: [halfdesk.io/docs/integrations/langchain](https://halfdesk.io/docs/integrations/langchain)
- Halfdesk: [halfdesk.io](https://halfdesk.io) · [GitHub](https://github.com/ArtKeyAi/halfdesk)
- The MCP server: [halfdesk-mcp](https://github.com/ArtKeyAi/halfdesk-mcp)
- LangChain MCP docs: [docs.langchain.com/oss/python/langchain/mcp](https://docs.langchain.com/oss/python/langchain/mcp)
- Security: [SECURITY.md](SECURITY.md)

## License

Apache-2.0. Made by ArtKey AI, which builds Halfdesk.
