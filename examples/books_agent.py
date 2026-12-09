"""Ask an agent to work in your Halfdesk suites, approving what it asks for in the app.

    pip install langchain-halfdesk "langchain[anthropic]"
    python examples/books_agent.py "Pay the oldest unpaid invoice in my Books suite."

Needs Node.js 18+, the Halfdesk app on this computer with Settings -> Other
agents -> "Let other agents control Halfdesk" on, and a model key
(ANTHROPIC_API_KEY for the default model; pass --model to use another).
"""

from __future__ import annotations

import argparse
import asyncio

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_halfdesk import HalfdeskApprovalMiddleware, HalfdeskToolkit


def ask_person(question: str) -> bool:
    """Halfdesk's yes/no question before an everyday approval, keeping a change or an undo."""
    return input(f"Halfdesk asks: {question} [y/N] ").strip().lower() == "y"


async def main(request: str, model: str, read_only: bool) -> None:
    async with HalfdeskToolkit(read_only=read_only, ask_person=ask_person) as toolkit:
        agent = create_agent(
            model,
            tools=toolkit.get_tools(),
            middleware=[HalfdeskApprovalMiddleware(toolkit)],
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "example"}}
        result = await agent.ainvoke({"messages": [{"role": "user", "content": request}]}, config)
        while "__interrupt__" in result:
            for approval in result["__interrupt__"][0].value["approvals"]:
                print("Waiting for you in Halfdesk:", approval["what"] or approval["message"])
            answer = input("Approve or reject it in Halfdesk, then press Enter (or type 'skip'): ")
            resume = {"wait": False} if answer.strip().lower() == "skip" else True
            result = await agent.ainvoke(Command(resume=resume), config)
        print(result["messages"][-1].content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("request")
    parser.add_argument("--model", default="anthropic:claude-sonnet-5")
    parser.add_argument("--read-only", action="store_true", help="only give the agent read-only tools")
    args = parser.parse_args()
    asyncio.run(main(args.request, args.model, args.read_only))
