# langchain-halfdesk

LangChain tools and middleware for [Halfdesk](https://halfdesk.io), the free, open-source desktop app that turns AI
workflows into AI Suites: apps with their own pages, records, actions and approvals, run by your own AI on your own
computer.

With this package a LangChain agent can read and run the suites in your Halfdesk app, and it pauses cleanly while
Halfdesk waits for you to approve spending, deleting or a safety change.

- **`HalfdeskToolkit`** starts Halfdesk's MCP server (`npx -y halfdesk-mcp@<pinned version>`) through LangChain's
  `langchain.mcp` and gives the agent its tools.
- **`HalfdeskApprovalMiddleware`** turns Halfdesk's "waiting for approval" results into a LangGraph interrupt. Resume
  the run after you decide in Halfdesk, and the model gets the real outcome. The action that asked for approval is
  never sent twice.

Full guide: **[halfdesk.io/docs/integrations/langchain](https://halfdesk.io/docs/integrations/langchain)**

## Requirements

- Python 3.11 or later.
- Node.js, so `npx` can start `halfdesk-mcp`.
- The [Halfdesk app](https://halfdesk.io/download), installed and running on the same computer.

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


async def main() -> None:
    async with HalfdeskToolkit() as toolkit:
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
                print("Waiting for you in Halfdesk:", approval["title"] or approval["message"])
            input("Approve or decline it in Halfdesk, then press Enter.")
            result = await agent.ainvoke(Command(resume=True), config)

        print(result["messages"][-1].content)


asyncio.run(main())
```

The tools are async (as all `langchain.mcp` tools are), so run the agent with `ainvoke` or `astream`.

## Approvals

Halfdesk keeps its own approvals. An agent can ask for spending, deleting or a change to a suite's safety settings, but
the action only runs after you approve it in the Halfdesk app. Until then the tool answers "Waiting for approval in
Halfdesk".

`HalfdeskApprovalMiddleware` looks at the tool results before each model call and handles those waits. Pick how with
`on_wait`:

| `on_wait` | What happens | Needs |
| --- | --- | --- |
| `"interrupt"` (default) | The run pauses with an interrupt whose value is `{"type": "halfdesk_approval", "approvals": [...]}`. Resume with `Command(resume=True)` after deciding in Halfdesk. The middleware checks each approval's status; anything still undecided pauses the run again. Resume with `{"wait": False}` to go on without waiting. | A checkpointer and a `thread_id` |
| `"poll"` | Waits in the same process, checking every `poll_interval` seconds (default 2) for up to `poll_timeout` seconds (default 300). | Nothing extra |
| `"return"` | Doesn't wait. The model is told the action is waiting for you and not to repeat it. | Nothing extra |

Each entry in `approvals` has `approval_id`, `title`, `kind` (for example `spending`), `suite_id`, `tool_name`,
`tool_call_id` and the server's `message`. Some may be `None`, depending on what the server sent.

When the approval is settled, the middleware replaces the waiting tool result with the outcome (approved with
Halfdesk's result, declined, or expired), so the model reads what really happened. It only asks Halfdesk for the
status; it can't approve anything itself.

The pause happens in its own step after the tool has run, so resuming doesn't call the Halfdesk tool again.

## Options

```python
HalfdeskToolkit(
    version="0.1.0",  # exact halfdesk-mcp release; "latest" and ranges are refused
    env={"NAME": "value"},  # extra variables for the server process
    read_only=True,  # only the tools the server marks read-only
    include=["..."],  # or pick tools by name
    exclude=["..."],
)
```

To run a local build of the server instead of the npm release:

```python
from langchain_halfdesk import HalfdeskToolkit, halfdesk_mcp_transport

transport = halfdesk_mcp_transport(command="node", args=["/path/to/halfdesk-mcp/dist/index.js"])
async with HalfdeskToolkit(target=transport) as toolkit:
    ...
```

`target` takes anything `langchain.mcp.MCPAdapter` accepts.

## What the server process gets

The MCP SDK starts stdio servers with a minimal environment (`PATH`, home and temp folders). This package adds only the
`HALFDESK_*` variables of your process and any `env` you pass, so keys such as `OPENAI_API_KEY` stay in your process.
The server version is pinned, never `@latest`.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt   # .venv\Scripts\pip on Windows
.venv/bin/pytest
```

The tests use an in-process fake of the Halfdesk MCP server, so they need neither Node.js nor the app.

## Links

- Guide: [halfdesk.io/docs/integrations/langchain](https://halfdesk.io/docs/integrations/langchain)
- Halfdesk: [halfdesk.io](https://halfdesk.io) · [GitHub](https://github.com/ArtKeyAi/halfdesk)
- LangChain MCP docs: [docs.langchain.com/oss/python/langchain/mcp](https://docs.langchain.com/oss/python/langchain/mcp)
- Security: [SECURITY.md](SECURITY.md)

## License

Apache-2.0. Made by ArtKey AI, which builds Halfdesk.
