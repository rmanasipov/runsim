"""What the agent layer says when the extra it needs is not installed.

``runsim.agent`` is part of runsim, but its frontends need more than a bare install has: the MCP
server needs pydantic and fastmcp (the ``mcp`` extra), the pydantic-ai toolset needs pydantic-ai
(the ``agent`` extra). ``runsim-mcp`` is installed either way, so without its extra it has to say
which one is missing rather than end in a traceback.

``None`` in ``sys.modules`` makes a module look uninstalled to ``import`` and to ``find_spec``.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent.parent


def run_without(*missing: str, argv: str = "[]") -> subprocess.CompletedProcess:
    """``runsim-mcp`` in a fresh interpreter where ``missing`` are not installed."""
    code = (
        "import sys\n"
        f"for name in {missing!r}:\n"
        "    sys.modules[name] = None\n"
        "from runsim.agent.mcp import main\n"
        f"raise SystemExit(main({argv}))\n"
    )
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


@pytest.mark.parametrize("missing", [("fastmcp",), ("pydantic",), ("pydantic", "fastmcp")])
def test_the_mcp_command_names_its_extra_when_it_is_missing(missing):
    done = run_without(*missing)

    assert done.returncode == 2
    assert "pip install 'runsim[mcp]'" in done.stderr
    for name in missing:
        assert name in done.stderr
    assert "Traceback" not in done.stderr


def test_the_mcp_command_runs_when_its_extra_is_installed():
    pytest.importorskip("fastmcp")

    done = run_without(argv="['--help']")

    assert done.returncode == 0, done.stderr
    assert "usage: runsim-mcp" in done.stdout


def test_the_script_starts_where_a_missing_extra_is_caught():
    """The script's target must not import pydantic itself, or the message is never reached."""
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]

    assert scripts["runsim-mcp"] == "runsim.agent.mcp:main"


@pytest.mark.parametrize("build", ["build_toolset", "build_agent"])
def test_the_pydantic_ai_toolset_names_its_extra_when_it_is_missing(build, monkeypatch):
    pytest.importorskip("pydantic")
    from runsim.agent import agent

    monkeypatch.setitem(sys.modules, "pydantic_ai", None)
    monkeypatch.setitem(sys.modules, "pydantic_ai.tools", None)
    arguments = ("a-model",) if build == "build_agent" else ()

    with pytest.raises(ImportError, match=r"pip install 'runsim\[agent\]'"):
        getattr(agent, build)(*arguments)


def test_the_tools_name_the_extras_when_pydantic_is_missing():
    """``runsim.agent.tools`` needs pydantic and no agent framework; either extra installs it."""
    code = "import sys\nsys.modules['pydantic'] = None\nimport runsim.agent.tools\n"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert done.returncode != 0
    message = done.stderr.strip().splitlines()[-1]
    assert message.startswith("ImportError: runsim.agent needs pydantic"), message
    assert "'runsim[mcp]'" in message
    assert "'runsim[agent]'" in message
