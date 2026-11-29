#!/usr/bin/env bash
#
# runsim.sh -- Unified CLI for reservoir simulators and PET examples
#
# Usage:
#   ./runsim.sh flow [flow-args...]              # Run native OPM Flow (passthrough)
#   ./runsim.sh flow-docker [flow-args...]        # Run OPM Flow via Docker (passthrough)
#   ./runsim.sh jutuldarcy [args...]              # Run JutulDarcy simulation
#   ./runsim.sh dumux [args...]                   # Run DuMux simulation
#   ./runsim.sh dumux-docker [args...]            # Run DuMux via Docker
#   ./runsim.sh pet [options] <example>           # Run PET example (DA/optimization)
#   ./runsim.sh egg [args...]                     # Egg model: both simulators + plots
#   ./runsim.sh johansen [args...]                # Johansen CO2 models: both simulators
#   ./runsim.sh case <name> [args...]             # Any registered case: both simulators
#   ./runsim.sh bench [args...]                   # All cases x both simulators, timed
#   ./runsim.sh optimize <case> [args...]         # Optimize injection rates
#   ./runsim.sh setup                             # Bootstrap environment
#   ./runsim.sh help                              # Show this help
#
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/simulators/common.sh"

SIMULATORS_DIR="${SCRIPT_DIR}/simulators"

# ── Help ─────────────────────────────────────────────────────────────
usage() {
    cat <<EOF
Usage: $(basename "$0") <command> [args...]

Commands:
  flow [flow-args...]           Run native OPM Flow (passthrough to binary)
  flow-docker [flow-args...]    Run OPM Flow via Docker (passthrough)
  jutuldarcy [args...]          Run JutulDarcy simulation
  dumux [args...]               Run DuMux simulation
  dumux-docker [args...]        Run DuMux via Docker
  pet [options] <example>       Run PET example (data assimilation / optimization)
  egg [args...]                 Run the Egg model with both simulators, plot + time
  johansen [args...]            Run the Johansen CO2 models with both simulators
  case <name> [args...]         Run any registered case (brugge, norne, ...) with both
  bench [args...]               Run every case with every simulator, report timings
  optimize <case> [args...]     Optimize injection rates (any case, any backend)
  setup                         Bootstrap environment (venv, PET, container engine)
  help                          Show this help

Examples:
  $(basename "$0") flow --version
  $(basename "$0") flow --output-dir=./out SPE1CASE1.DATA
  $(basename "$0") flow-docker --output-dir=./out SPE1CASE1.DATA
  $(basename "$0") pet --list
  $(basename "$0") pet 3dBox/tiny
  $(basename "$0") pet 3dBox/tiny --simulator flow-docker
  $(basename "$0") egg
  $(basename "$0") johansen --model npd5 --injection-years 25
  $(basename "$0") case brugge
  $(basename "$0") case norne --simulator opm-flow
  $(basename "$0") bench --skip-fullfield
  $(basename "$0") optimize egg --backend ensemble --backend pet
  $(basename "$0") optimize brugge --backend pymoo
  $(basename "$0") setup
EOF
}

# ── Flow (native) ───────────────────────────────────────────────────
cmd_flow() {
    local flow_bin=""

    # 1. Check opm-build location
    local build_bin="${PROJECT_ROOT}/opm-build/opm-install/bin/flow"
    if [ -x "$build_bin" ]; then
        flow_bin="$build_bin"
    fi

    # 2. Check venv wrapper (only if it's not the docker wrapper)
    if [ -z "$flow_bin" ]; then
        local venv_bin="${VENV_DIR}/bin/flow"
        if [ -x "$venv_bin" ] && ! grep -q "docker" "$venv_bin" 2>/dev/null; then
            flow_bin="$venv_bin"
        fi
    fi

    # 3. Check system PATH
    if [ -z "$flow_bin" ]; then
        flow_bin=$(command -v flow 2>/dev/null || true)
    fi

    if [ -z "$flow_bin" ]; then
        err "Native flow binary not found."
        err "Install with: ./simulators/opm/install.sh"
        exit 1
    fi

    exec "$flow_bin" "$@"
}

# ── Flow (Docker) ───────────────────────────────────────────────────
cmd_flow_docker() {
    local wrapper="${VENV_DIR}/bin/flow-docker"

    if [ ! -x "$wrapper" ]; then
        err "flow-docker wrapper not found."
        err "Run: ./runsim.sh setup  or  ./simulators/opm/install-docker.sh"
        exit 1
    fi

    exec "$wrapper" "$@"
}

# ── JutulDarcy ──────────────────────────────────────────────────────
cmd_jutuldarcy() {
    exec bash "${SIMULATORS_DIR}/jutuldarcy/run.sh" "$@"
}

# ── DuMux (native) ─────────────────────────────────────────────────
cmd_dumux() {
    exec bash "${SIMULATORS_DIR}/dumux/run.sh" "$@"
}

# ── DuMux (Docker) ─────────────────────────────────────────────────
cmd_dumux_docker() {
    err "dumux-docker is not yet implemented."
    err "See simulators/dumux/Dockerfile for manual Docker usage."
    exit 1
}

# ── PET ─────────────────────────────────────────────────────────────
cmd_pet() {
    exec bash "${SIMULATORS_DIR}/pet/run.sh" "$@"
}

# ── Benchmark examples ──────────────────────────────────────────────
# Thin wrappers over the scripts in examples/, run with the venv Python so
# they work without activating the environment first.
run_example() {
    local script="$1"; shift
    if [ ! -x "$PYTHON" ]; then
        err "Virtual environment not found at ${VENV_DIR}. Run: ./runsim.sh setup"
        exit 1
    fi
    exec "$PYTHON" "${SCRIPT_DIR}/examples/${script}" "$@"
}

cmd_egg()          { run_example run_egg.py "$@"; }
cmd_johansen()     { run_example run_johansen.py "$@"; }
cmd_case()         { run_example run_case.py "$@"; }
cmd_bench()        { run_example benchmark.py "$@"; }
cmd_optimize()     { run_example optimize.py "$@"; }

# ── Setup ───────────────────────────────────────────────────────────
cmd_setup() {
    exec bash "${SIMULATORS_DIR}/setup_env.sh" "$@"
}

# ── Dispatch ────────────────────────────────────────────────────────
CMD="${1:-help}"
case "$CMD" in
    flow)         shift; cmd_flow "$@" ;;
    flow-docker)  shift; cmd_flow_docker "$@" ;;
    jutuldarcy)   shift; cmd_jutuldarcy "$@" ;;
    dumux)        shift; cmd_dumux "$@" ;;
    dumux-docker) shift; cmd_dumux_docker "$@" ;;
    pet)          shift; cmd_pet "$@" ;;
    egg)          shift; cmd_egg "$@" ;;
    johansen)     shift; cmd_johansen "$@" ;;
    case)         shift; cmd_case "$@" ;;
    bench)        shift; cmd_bench "$@" ;;
    optimize)     shift; cmd_optimize "$@" ;;
    setup)        shift; cmd_setup "$@" ;;
    help|--help|-h) usage ;;
    *)
        err "Unknown command: $CMD"
        echo ""
        usage
        exit 1
        ;;
esac
