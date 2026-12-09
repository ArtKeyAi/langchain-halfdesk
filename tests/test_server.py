from __future__ import annotations

import pytest

from langchain_halfdesk import HALFDESK_MCP_VERSION, halfdesk_mcp_transport


def test_default_runs_pinned_package_with_npx(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in [k for k in __import__("os").environ if k.startswith("HALFDESK_")]:
        monkeypatch.delenv(key)
    transport = halfdesk_mcp_transport()
    assert transport.command == "npx"
    assert transport.args == ["-y", f"halfdesk-mcp@{HALFDESK_MCP_VERSION}"]
    assert transport.env is None  # the MCP SDK's minimal default environment
    assert transport.keep_alive is True


@pytest.mark.parametrize("version", ["latest", "^0.1.0", "0.1", "", "0.1.0 ; rm -rf /", "v0.1.0"])
def test_refuses_anything_but_an_exact_version(version: str) -> None:
    with pytest.raises(ValueError, match="exact halfdesk-mcp release"):
        halfdesk_mcp_transport(version=version)


@pytest.mark.parametrize("version", ["0.2.0", "1.10.3", "0.3.0-beta.1"])
def test_accepts_exact_versions(version: str) -> None:
    assert halfdesk_mcp_transport(version=version).args[-1] == f"halfdesk-mcp@{version}"


def test_passes_only_halfdesk_variables_and_explicit_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HALFDESK_PROFILE", "work")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-halfdesk")
    transport = halfdesk_mcp_transport(env={"EXTRA": "1", "HALFDESK_PROFILE": "home"})
    assert transport.env is not None
    assert transport.env["HALFDESK_PROFILE"] == "home"
    assert transport.env["EXTRA"] == "1"
    assert "OPENAI_API_KEY" not in transport.env


def test_local_build_override() -> None:
    transport = halfdesk_mcp_transport(command="node", args=["dist/index.js"], cwd="/tmp", keep_alive=False)
    assert (transport.command, transport.args, transport.cwd, transport.keep_alive) == (
        "node",
        ["dist/index.js"],
        "/tmp",
        False,
    )
