"""The MCP server: every tool registered, and the job store hidden from the schema."""

from __future__ import annotations

import pytest

from runsim.agent.jobs import JobStore
from runsim.agent.mcp.server import tool_input_schema
from runsim.agent.tools import TOOLS

fastmcp = pytest.importorskip("fastmcp")


@pytest.fixture
def server(tmp_path):
    from runsim.agent.mcp.server import build_server

    return build_server(jobs=JobStore(tmp_path / "jobs"))


async def _tools(server) -> dict:
    """The registered tools, keyed by name (fastmcp 4 returns a sequence)."""
    return {tool.name: tool for tool in await server.list_tools()}


@pytest.mark.anyio
async def test_every_runsim_tool_is_registered(server):
    names = set(await _tools(server))
    assert {t.name for t in TOOLS} <= names


@pytest.mark.anyio
async def test_the_job_tools_are_registered_too(server):
    names = set(await _tools(server))
    assert {"job_status", "list_jobs", "cancel_job"} <= names


@pytest.mark.anyio
async def test_the_job_store_is_not_an_argument_an_agent_can_pass(server):
    # `jobs` is injected by the server. If it leaked into the schema a model
    # could point the store anywhere on disk.
    tools = await _tools(server)
    for name in ("start_simulation", "start_optimization"):
        schema = tool_input_schema(tools[name])
        assert "jobs" not in schema.get("properties", {}), name


@pytest.mark.anyio
async def test_every_tool_carries_a_description(server):
    tools = await _tools(server)
    for name, tool in tools.items():
        assert (tool.description or "").strip(), f"{name} has no description"


@pytest.mark.anyio
async def test_the_catalog_tool_really_answers_through_mcp(server):
    """End to end: a client calling `catalog` gets this machine's real inventory."""
    result = await server.call_tool("catalog", {})
    # fastmcp 4 returns a ToolResult; the JSON a client receives is structured_content.
    payload = result.structured_content
    assert payload["simulators"], "the catalog came back with no simulators at all"
    assert payload["cases"], "the catalog came back with no cases at all"
    # Every simulator entry carries the verdict and the evidence for it, plus
    # the metadata a caller needs before submitting a run.
    for entry in payload["simulators"]:
        assert {"name", "available", "version", "reason"} <= set(entry)
        assert {"licence", "capabilities", "needs_main_thread"} <= set(entry)
        assert entry["available"] or entry["reason"], entry


@pytest.mark.anyio
async def test_a_bad_case_name_comes_back_as_an_error_not_a_crash(server):
    """An agent calling with a wrong name must get a message it can act on."""
    with pytest.raises(Exception) as caught:
        await server.call_tool(
            "start_optimization",
            {"request": {"case": "atlantis", "output_dir": "/tmp/x"}},
        )
    assert "atlantis" in str(caught.value) or "Known cases" in str(caught.value)


@pytest.mark.anyio
async def test_a_real_mcp_client_can_list_and_call(tmp_path):
    """The full protocol path: initialize, tools/list, tools/call.

    Calling the server object directly skips MCP's own serialisation; this does
    not, so it is the test that proves a client can actually use the server.
    """
    from fastmcp import Client

    from runsim.agent.jobs import JobStore
    from runsim.agent.mcp.server import build_server

    async with Client(build_server(jobs=JobStore(tmp_path / "jobs"))) as client:
        advertised = {tool.name for tool in await client.list_tools()}
        assert {"catalog", "validate_setup", "start_simulation", "job_status"} <= advertised

        answer = await client.call_tool("validate_setup", {"setup": {}})
        assert answer.structured_content["ok"] is False
        # The message must name the field, not leak a bare KeyError repr.
        assert "'name'" in answer.structured_content["problems"][0]
        assert "KeyError" not in answer.structured_content["problems"][0]


class TestItWorksOnBothFastmcpMajors:
    """The supported window is `fastmcp>=3.4,<5`.

    An application has to resolve one fastmcp for everything it installs.
    `fastapi-mcp` 0.4.0 holds `mcp` 1.27, which only fastmcp 3.x fits, while
    this package is developed against 4.x -- so the window spans both majors and
    only the portable subset of the API may be used. The CI leg
    `uv run --with 'fastmcp>=3.4,<4' pytest packages/runsim-agent` proves the
    lower end; these keep the subset honest in between.
    """

    @pytest.mark.anyio
    async def test_the_schema_is_readable_without_knowing_the_version(self, server):
        tools = await _tools(server)
        schema = tool_input_schema(tools["catalog"])
        assert isinstance(schema, dict)
        assert "properties" in schema or schema.get("type") == "object"

    @pytest.mark.anyio
    async def test_it_reads_a_client_side_tool_too(self, server):
        """The attribute differs *across the wire*, not just across versions.

        Server side it is `parameters` on both majors; client side it is
        `inputSchema` on fastmcp 3.4 with MCP SDK 1.x and `input_schema` on 4.1
        with SDK 2.x. Measured on both.
        """
        from fastmcp import Client

        async with Client(server) as client:
            tools = {tool.name: tool for tool in await client.list_tools()}
        schema = tool_input_schema(tools["catalog"])
        assert isinstance(schema, dict)

    @pytest.mark.anyio
    async def test_reading_it_does_not_trip_a_deprecation_warning(self, server):
        """`inputSchema` still works on 4.x and warns; the helper must not use it."""
        import warnings

        from fastmcp import Client

        async with Client(server) as client:
            tools = {tool.name: tool for tool in await client.list_tools()}

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            try:
                from fastmcp.utilities.logging import FastMCPDeprecationWarning

                warnings.simplefilter("error", FastMCPDeprecationWarning)
            except ImportError:
                pass  # older fastmcp, no such class
            tool_input_schema(tools["catalog"])

    def test_the_helper_says_so_when_the_attribute_moves_again(self):
        from runsim.agent.mcp.server import tool_input_schema as helper

        class Nothing:
            pass

        with pytest.raises(AttributeError, match="moved it again"):
            helper(Nothing())

    def test_build_server_is_public_because_a_host_mounts_it(self):
        """A host mounts it under the namespace `runsim`."""
        from runsim.agent import mcp as package
        from runsim.agent.mcp import server as module

        assert "build_server" in module.__all__
        assert "build_server" in package.__all__
        assert "namespace=" in (module.build_server.__doc__ or ""), (
            "the portable mount keyword should be written down where a host will look"
        )
