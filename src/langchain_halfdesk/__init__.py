"""LangChain integration for Halfdesk.

- :class:`HalfdeskToolkit` starts Halfdesk's MCP server (``halfdesk-mcp``) and
  gives an agent the tools to read and run the suites in a person's Halfdesk app.
- :class:`HalfdeskApprovalMiddleware` pauses the agent while Halfdesk waits for
  a click in the app (spending, deleting, safety changes), then gives the model
  the real outcome.
"""

from ._version import __version__
from .approvals import ApprovalOutcome, PendingApproval, pending_approval_from
from .middleware import INTERRUPT_TYPE, HalfdeskApprovalMiddleware, wants_to_stop_waiting
from .server import HALFDESK_MCP_PACKAGE, HALFDESK_MCP_VERSION, halfdesk_mcp_transport
from .toolkit import AskPerson, HalfdeskToolkit, is_read_only

__all__ = [
    "HALFDESK_MCP_PACKAGE",
    "HALFDESK_MCP_VERSION",
    "INTERRUPT_TYPE",
    "ApprovalOutcome",
    "AskPerson",
    "HalfdeskApprovalMiddleware",
    "HalfdeskToolkit",
    "PendingApproval",
    "__version__",
    "halfdesk_mcp_transport",
    "is_read_only",
    "pending_approval_from",
    "wants_to_stop_waiting",
]
