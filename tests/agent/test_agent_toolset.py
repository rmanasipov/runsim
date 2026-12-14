"""The pydantic-ai toolset: the same tools, with the job store bound, not exposed."""

from __future__ import annotations

import pytest

from runsim.agent.jobs import JobStore
from runsim.agent.tools import TOOLS

pytest.importorskip("pydantic_ai")


@pytest.fixture
def toolset(tmp_path):
    from runsim.agent.agent import build_toolset

    return build_toolset(jobs=JobStore(tmp_path / "jobs"))


def test_every_runsim_tool_is_in_the_toolset(toolset):
    names = {t.name for t in toolset}
    assert {t.name for t in TOOLS} <= names


def test_the_job_tools_are_in_the_toolset(toolset):
    names = {t.name for t in toolset}
    assert {"job_status", "list_jobs", "cancel_job"} <= names


def test_the_mcp_server_and_the_toolset_expose_the_same_names(tmp_path):
    """The two frontends must not drift: they are built from one registry."""
    pytest.importorskip("fastmcp")
    import anyio

    from runsim.agent.agent import build_toolset
    from runsim.agent.mcp.server import build_server

    store = JobStore(tmp_path / "jobs")
    toolset_names = {t.name for t in build_toolset(jobs=store)}
    server = build_server(jobs=store)
    served = anyio.run(lambda: _names(server))
    assert toolset_names == served


async def _names(server) -> set[str]:
    return {tool.name for tool in await server.list_tools()}


def test_the_system_prompt_tells_the_agent_to_poll(toolset):
    # The single most common way to misuse this layer is to treat a Job as a result.
    from runsim.agent.agent import SYSTEM_PROMPT

    assert "job_status" in SYSTEM_PROMPT
    assert "catalog" in SYSTEM_PROMPT
