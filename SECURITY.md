# Security policy

## Reporting a problem

Please report security problems privately through
[GitHub's vulnerability reporting](https://github.com/ArtKeyAi/langchain-halfdesk/security/advisories/new), not in a
public issue, discussion or pull request.

Include what you can:

- what the problem is and what an attacker could do with it;
- the steps to reproduce it, or a proof of concept;
- the versions of `langchain-halfdesk`, `langchain`, `halfdesk-mcp` and the Halfdesk app, and your operating system.

We'll confirm we received it, keep you posted while we fix it, and credit you in the advisory unless you'd rather not
be named.

## What's in scope

- This package: how it starts `halfdesk-mcp`, which environment variables it passes to it, and how
  `HalfdeskApprovalMiddleware` reads and reports approvals.

A problem in the Halfdesk app or in `halfdesk-mcp` belongs in the
[Halfdesk repository](https://github.com/ArtKeyAi/halfdesk/security/advisories/new). A problem in LangChain, LangGraph
or FastMCP belongs with their maintainers. Tell us too if this package makes it worse.

## How this package handles your data

- It runs `npx -y halfdesk-mcp@<version>` with an exact, pinned version, never `@latest`.
- The server process gets the MCP SDK's minimal environment (`PATH`, home and temp folders) plus the `HALFDESK_*`
  variables of the calling process and any `env` you pass. Your other environment variables, such as model API keys,
  are not passed on.
- Approvals for spending, deleting and safety changes stay in the Halfdesk app. Resuming a paused run only makes this
  package ask Halfdesk for the approval's status; it can't approve anything.
- Halfdesk's yes/no questions (before an everyday approval, keeping a suite change or undoing a run) are answered only by
  the `ask_person` function you pass. Without one, or if it fails, the answer is no and nothing changes.
- It sends no telemetry.

## Supported versions

Security fixes go into the latest release.
