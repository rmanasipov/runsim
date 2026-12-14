"""The wire types of the tool layer.

Every tool takes and returns one of these. They are pydantic models so that the
MCP server and the pydantic-ai toolset both get a JSON schema for free, and so
that a wrong call is refused with a message naming the field rather than raising
somewhere inside a simulator.

Nothing here imports ``runsim``: the schemas describe the conversation, and
:mod:`runsim.agent.tools` does the work.
"""

from __future__ import annotations

from typing import Any, Literal

try:
    from pydantic import BaseModel, ConfigDict, Field
except ImportError:
    # Every module of runsim.agent that needs pydantic gets it through this one, so this is the
    # one place that has to say which extra installs it.
    raise ImportError(
        "runsim.agent needs pydantic, which is not installed: pip install 'runsim[mcp]' "
        "(the MCP server) or 'runsim[agent]' (the pydantic-ai toolset)"
    ) from None

__all__ = [
    "SimulatorInfo",
    "OptimizerInfo",
    "CaseInfo",
    "Catalog",
    "ValidationReport",
    "SeriesRequest",
    "Series",
    "SummaryReport",
    "SimulationRequest",
    "OptimizationRequest",
    "SetupRequest",
    "Job",
    "JobList",
    "RunRecord",
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ── the catalogue: what this installation can actually do ──────────────────────


class SimulatorInfo(_Model):
    """One simulator: what it is, and whether it can run here.

    ``available`` means **can run now**. It is the backend's own verdict
    (``Simulator.readiness()``), so a container wrapper whose engine is stopped
    reports false with the fix in ``reason``.
    """

    name: str = Field(description="Canonical name, as make_simulator takes it.")
    available: bool = Field(description="True when this backend can run right now.")
    version: str = Field(description="Version string, or the reason when unavailable.")
    reason: str = Field(default="", description="Why it cannot run, with what to do about it.")
    licence: str = Field(default="", description="The backend's own licence.")
    capabilities: list[str] = Field(
        default_factory=list,
        description="What it can do: eclipse-deck, co2, adjoint, thermal, ...",
    )
    cost_class: str = Field(default="", description="cheap | moderate | expensive.")
    needs_main_thread: bool = Field(
        default=False,
        description="True when it cannot run as a job: it must have the main thread.",
    )


class OptimizerInfo(_Model):
    """One optimisation backend and whether its dependencies are installed."""

    name: str
    available: bool
    detail: str = Field(default="", description="Why it is unavailable, when it is.")


class CaseInfo(_Model):
    """One built-in benchmark case."""

    name: str = Field(description="Key of runsim.cases.CASES, e.g. 'egg' or 'norne-co2'.")
    description: str = ""
    simulators: list[str] | None = Field(
        default=None,
        description="The simulators this case can run on, when it cannot run on all of them "
        "(SPE11-A: opm-flow only). None means any simulator in Catalog.simulators.",
    )


class Catalog(_Model):
    """Everything this installation offers, in one call.

    An agent should fetch this first: it is cheap, it never runs a simulation,
    and it stops the agent proposing a simulator or optimiser that is not here.
    """

    simulators: list[SimulatorInfo]
    optimizers: list[OptimizerInfo]
    cases: list[CaseInfo]
    runsim_version: str


# ── validation: the cheap way to fail ──────────────────────────────────────────


class ValidationReport(_Model):
    """What is wrong with an optimisation setup, before anything is simulated."""

    ok: bool = Field(description="True when the setup is ready to run.")
    problems: list[str] = Field(
        default_factory=list,
        description="One sentence per problem, each naming what to change.",
    )
    signature: str | None = Field(
        default=None,
        description="Stable hash of the setup; two setups with the same signature "
        "share a checkpoint cache. None when the setup does not validate.",
    )
    n_parameters: int | None = None


# ── results ───────────────────────────────────────────────────────────────────


class SeriesRequest(_Model):
    """Which summary vectors to read out of a finished run."""

    path: str = Field(description="Path to the run's output: a deck base path or a directory.")
    keywords: list[str] = Field(
        description="Eclipse summary keywords, e.g. ['FOPT', 'FWPT', 'WBHP']."
    )
    well: str | None = Field(
        default=None, description="Well name, for well-level keywords (WBHP, WOPR, ...)."
    )
    source: Literal["opm-flow", "jutuldarcy"] = "opm-flow"


class Series(_Model):
    """One summary vector."""

    keyword: str
    well: str | None = None
    unit: str = ""
    days: list[float]
    values: list[float]


class SummaryReport(_Model):
    """The requested vectors, plus what the run contains."""

    series: list[Series]
    wells: list[str] = Field(default_factory=list)
    missing: list[str] = Field(
        default_factory=list, description="Requested keywords the run does not have."
    )
    n_steps: int = 0


class RunRecord(_Model):
    """A stored optimisation run, as RunStore keeps it.

    Field names follow runsim's ``OptimizationResult``: the figure of merit is
    ``best_value`` there, and ``baseline_value`` is what it is measured against.
    """

    name: str
    best_objective: float | None = Field(
        default=None, description="OptimizationResult.best_value."
    )
    baseline_objective: float | None = Field(
        default=None, description="The unoptimised value, for comparison."
    )
    n_evaluations: int | None = None
    objective_name: str = ""
    optimizer: str = ""
    converged: bool = False
    message: str = ""
    wall_time: float | None = None


# ── jobs: simulation and optimisation never block a tool call ─────────────────


class SimulationRequest(_Model):
    """Run one deck through one simulator."""

    deck: str = Field(description="Path to the .DATA deck.")
    simulator: str = Field(default="opm-flow", description="A name from Catalog.simulators.")
    output_dir: str | None = Field(
        default=None, description="Where results go. Defaults to a directory beside the deck."
    )
    case_name: str | None = None


class OptimizationRequest(_Model):
    """Run one optimisation over a built-in case.

    The case supplies ``control_spec`` and ``apply_controls``, which is how
    controls reach a deck. To run a *declarative* setup against a deck of your
    own, use ``start_setup_optimization`` (a ``SetupRequest``).
    """

    case: str = Field(description="A name from Catalog.cases, e.g. 'egg' or 'norne-co2'.")
    output_dir: str = Field(description="Root for per-evaluation decks and simulator output.")
    simulator: str = Field(default="opm-flow", description="A name from Catalog.simulators.")
    backend: str = Field(
        default="ensemble", description="An optimiser name from Catalog.optimizers."
    )
    case_options: dict[str, Any] = Field(
        default_factory=dict, description="Settings the case needs to build its deck."
    )
    spec_options: dict[str, Any] = Field(
        default_factory=dict, description="Control-spec settings: periods, bounds."
    )
    backend_options: dict[str, Any] = Field(
        default_factory=dict, description="Optimiser settings, e.g. max_evaluations, seed."
    )
    store: str | None = Field(
        default=None, description="RunStore root; the result is saved there when given."
    )
    store_name: str | None = Field(default=None, description="Name to save the run under.")


class SetupRequest(_Model):
    """Run a declarative OptimizationSetup against the deck it names.

    This is the form a web form or an agent can write: ``setup`` is JSON, not a
    Python class. Validate it with ``validate_setup`` first -- a setup that does
    not validate is refused here rather than started and failed.
    """

    setup: dict[str, Any] = Field(description="OptimizationSetup.to_dict() form.")
    output_dir: str = Field(
        description="Root for per-candidate decks and simulator output. The job also keeps its "
        "checkpoint (checkpoint.jsonl) here: submitting the same setup into the same directory "
        "resumes it, and a directory that holds another setup's checkpoint is refused."
    )
    keep_runs: bool = Field(default=False, description="Keep every candidate's simulator output.")
    store: str | None = Field(
        default=None, description="RunStore root; the result is saved there when given."
    )
    store_name: str | None = Field(default=None, description="Name to save the run under.")


class Job(_Model):
    """A started simulation or optimisation.

    A tool call starts a job and returns at once. Poll with ``job_status`` --
    a reservoir simulation is minutes to hours, far past any tool timeout.
    """

    id: str
    kind: Literal["simulation", "optimization"]
    state: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    created: str = Field(description="UTC ISO-8601.")
    finished: str | None = None
    detail: str = Field(default="", description="Progress line, or the error when failed.")
    output_dir: str | None = None
    result: dict[str, Any] | None = Field(default=None, description="Set once the job succeeded.")

    @property
    def done(self) -> bool:
        return self.state in ("succeeded", "failed", "cancelled")


class JobList(_Model):
    jobs: list[Job]
