# Changelog

Every release of `langchain-halfdesk`, newest first. Versions follow [Semantic Versioning](https://semver.org).

## 0.1.0

The first release.

- **`HalfdeskToolkit`** starts [`halfdesk-mcp`](https://github.com/ArtKeyAi/halfdesk-mcp) 0.1.0 over stdio and gives
  a LangChain agent Halfdesk's 30 tools, with read-only and name filters.
- **Halfdesk's questions get an answer.** Halfdesk asks yes/no questions through MCP elicitation; the toolkit's own
  client passes them to your `ask_person` function, and answers no without one.
- **`HalfdeskApprovalMiddleware`** turns Halfdesk's `waiting_for_approval` results into a LangGraph interrupt, polls,
  or tells the model. On resume it checks the approval and gives the model the real outcome, without sending the
  action twice.
- Python 3.11 to 3.13, LangChain 1.5 or later.
