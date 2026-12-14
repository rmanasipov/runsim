"""The tools page (``docs/agent-tools.md``) against the tools it describes.

It was the agent layer's README when that was a distribution, and it once said that no tool runs a
declarative setup while ``start_setup_optimization`` was registered and did. Its tool table is
hand-written, so this ties it to what an agent is actually given:
:data:`runsim.agent.tools.TOOLS` and the three job tools each frontend adds. A tool added, renamed
or removed without the page fails here.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from runsim.agent.tools import TOOLS

README = Path(__file__).parent.parent.parent / "docs" / "agent-tools.md"

#: The tools each frontend defines itself, because they close over its job store. They are not in
#: ``TOOLS``; ``test_the_job_tools_are_the_ones_a_frontend_adds`` keeps this tuple honest.
JOB_TOOLS = ("job_status", "list_jobs", "cancel_job")

#: What the cost column says for a tool that begins a simulation.
STARTS_A_JOB = "starts a job"


def tool_rows() -> list[tuple[list[str], str]]:
    """``(tool names, cost)`` for each row of the table under "The tools"."""
    if not README.is_file():
        pytest.skip("no README beside the package (an installed copy)")
    section = README.read_text(encoding="utf-8").split("## The tools", 1)
    assert len(section) == 2, 'the README has no "## The tools" section'
    rows: list[tuple[list[str], str]] = []
    for line in section[1].split("\n## ", 1)[0].splitlines():
        if not line.startswith("|") or set(line) <= set("|- "):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] == "Tool":
            continue
        assert len(cells) == 3, f"cannot read this row of the tool table: {line!r}"
        names = re.findall(r"`([a-z_]+)`", cells[0])
        assert names, f"no tool name in this row of the tool table: {line!r}"
        rows.append((names, cells[1]))
    return rows


def test_the_table_names_exactly_the_registered_tools() -> None:
    documented = [name for names, _ in tool_rows() for name in names]
    registered = [tool.name for tool in TOOLS] + list(JOB_TOOLS)

    assert sorted(documented) == sorted(registered), (
        f"missing from the README: {sorted(set(registered) - set(documented))}; "
        f"in the README but not registered: {sorted(set(documented) - set(registered))}"
    )


def test_the_cost_column_says_which_tools_start_a_job() -> None:
    starts_work = {tool.name: tool.starts_work for tool in TOOLS}

    for names, cost in tool_rows():
        for name in names:
            if name not in starts_work:
                continue  # the test above reports it
            assert (STARTS_A_JOB in cost) == starts_work[name], (
                f"{name}: the README's cost is {cost!r}, but starts_work is {starts_work[name]}"
            )


def test_the_job_tools_are_the_ones_a_frontend_adds(tmp_path: Path) -> None:
    pytest.importorskip("pydantic_ai")
    from runsim.agent.agent import build_toolset
    from runsim.agent.jobs import JobStore

    exposed = {tool.name for tool in build_toolset(jobs=JobStore(tmp_path / "jobs"))}

    assert exposed - {tool.name for tool in TOOLS} == set(JOB_TOOLS)
