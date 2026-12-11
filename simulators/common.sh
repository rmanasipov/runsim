#!/usr/bin/env bash
#
# common.sh -- Shared helpers and path resolution for all simulator scripts
#
# Source this file at the top of every script:
#   From simulators/:   source "$(cd "$(dirname "$0")" && pwd)/common.sh"
#   From simulators/X/: source "$(cd "$(dirname "$0")/.." && pwd)/common.sh"
#
# Provides:
#   SIMULATORS_DIR  -- absolute path to simulators/
#   PROJECT_DIR     -- absolute path to runsim/
#   PROJECT_ROOT    -- absolute path to opm/ (parent of runsim)
#   VENV_DIR        -- absolute path to runsim/.venv/
#   PYTHON          -- path to venv Python
#   PIP             -- path to venv pip
#   info(), ok(), warn(), err() -- colored output helpers
#   container_engines(), container_engine(), container_ready(),
#   container_start_hint(), container_engine_hint()
#                   -- container runtime resolution (docker first, then podman)

SIMULATORS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SIMULATORS_DIR")"
PROJECT_ROOT="$(dirname "$PROJECT_DIR")"
VENV_DIR="${PROJECT_DIR}/.venv"
PYTHON="${VENV_DIR}/bin/python"
PIP="${VENV_DIR}/bin/pip"

info()  { printf "\033[1;34m[INFO]\033[0m  %s\n" "$*"; }
ok()    { printf "\033[1;32m[OK]\033[0m    %s\n" "$*"; }
warn()  { printf "\033[1;33m[WARN]\033[0m  %s\n" "$*"; }
err()   { printf "\033[1;31m[ERROR]\033[0m %s\n" "$*" >&2; }

# ── Container runtime ─────────────────────────────────────────────────
#
# runsim supports both Podman and Docker. Podman is preferred when both are
# installed because it is rootless and is the default on this project's macOS
# hosts. Override with:
#
#   export RUNSIM_CONTAINER_ENGINE=docker
#
# container_engine        -- echo the engine binary name, empty if none found
# container_ready         -- exit 0 when the engine is installed AND its
#                            daemon / VM is up and able to run containers
# container_engine_hint   -- print actionable install/start instructions

# docker first -- the CLI in front of whatever `docker context` is current --
# then podman. The engine that is *running* wins over the one merely installed,
# so a machine with both installed and one started just works.
# RUNSIM_CONTAINER_ENGINE forces one, and then it is the only one considered.
container_engines() {
    if [ -n "${RUNSIM_CONTAINER_ENGINE:-}" ]; then
        echo "$RUNSIM_CONTAINER_ENGINE"
        return
    fi
    echo "docker podman"
}

container_engine() {
    local engine first=""
    for engine in $(container_engines); do
        command -v "$engine" &>/dev/null || continue
        [ -n "$first" ] || first="$engine"
        if "$engine" info &>/dev/null; then
            echo "$engine"
            return
        fi
    done
    # None is running: name the first one installed, so a caller has something
    # to report, and let container_ready() be the thing that says no.
    [ -n "$first" ] && echo "$first"
}

container_ready() {
    local engine
    engine="$(container_engine)"
    [ -n "$engine" ] || return 1
    "$engine" info &>/dev/null
}

# For the message only: the run path treats every docker context alike, and
# only the advice differs, because "start Docker Desktop" is wrong for a context
# that is not Docker Desktop.
container_start_hint() {
    case "$1" in
        podman) echo "Run: podman machine start. If that fails or changes nothing, see what 'podman machine list' says: when it calls the machine running while 'podman info' still fails, run 'podman machine stop' and start it again. To use Docker instead, set RUNSIM_CONTAINER_ENGINE=docker" ;;
        *)      case "$(docker context show 2>/dev/null)" in
                    orbstack)      echo "Run: orbctl start" ;;
                    desktop-linux) echo "Start Docker Desktop" ;;
                    *)             echo "Start the engine behind your current docker context" ;;
                esac ;;
    esac
}

container_engine_hint() {
    local engine installed=""
    for engine in $(container_engines); do
        command -v "$engine" &>/dev/null && installed="$installed $engine"
    done

    if [ -z "$installed" ]; then
        err "No container engine found (looked for:$(container_engines | sed 's/^/ /'))."
        err "Install OrbStack:  brew install --cask orbstack"
        err "Or Podman:         brew install podman && podman machine init && podman machine start"
        return
    fi

    for engine in $installed; do
        err "$engine is installed but not running. $(container_start_hint "$engine")"
    done
}
