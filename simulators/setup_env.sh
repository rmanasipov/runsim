#!/usr/bin/env bash
#
# setup_env.sh -- Bootstrap the Python environment and the OPM container wrapper
#
# Works with either Podman (preferred) or Docker as the container engine.
# This script is idempotent: safe to run multiple times.
#
# Usage:
#   ./simulators/setup_env.sh
#   ./simulators/setup_env.sh --python 3.12          # pin the venv interpreter
#   ./simulators/setup_env.sh --zip-dir /path/to/zips  # install PET from local zips
#   ./simulators/setup_env.sh --skip-container       # venv + packages only
#   ./simulators/setup_env.sh --skip-jutuldarcy      # leave out the Julia stack
#
set -uo pipefail

source "$(cd "$(dirname "$0")" && pwd)/common.sh"

OPM_IMAGE="${RUNSIM_OPM_IMAGE:-docker.io/openporousmedia/opmreleases:latest}"
PY_VERSION="${RUNSIM_PYTHON_VERSION:-3.12}"
ZIP_DIR="${RUNSIM_PET_ZIP_DIR:-}"
SKIP_CONTAINER=false
SKIP_JUTULDARCY=false

while [ $# -gt 0 ]; do
    case "$1" in
        --python)          PY_VERSION="$2"; shift 2 ;;
        --zip-dir)         ZIP_DIR="$2"; shift 2 ;;
        --skip-container)  SKIP_CONTAINER=true; shift ;;
        --skip-jutuldarcy) SKIP_JUTULDARCY=true; shift ;;
        --help|-h)
            sed -n '2,15p' "$0"; exit 0 ;;
        *) shift ;;
    esac
done

# ── Python venv ────────────────────────────────────────────────────────
info "━━━ Python environment ━━━"

if [ ! -x "$PYTHON" ]; then
    info "Creating virtual environment at ${VENV_DIR} (Python ${PY_VERSION})..."
    if command -v uv &>/dev/null; then
        uv venv --python "$PY_VERSION" "$VENV_DIR" || exit 1
        # uv venvs ship without pip; add it so the -e installs below work.
        "$PYTHON" -m ensurepip --upgrade -q 2>/dev/null \
            || uv pip install --python "$PYTHON" pip -q
    else
        PY_BIN="$(command -v "python${PY_VERSION}" || command -v python3)"
        "$PY_BIN" -m venv "$VENV_DIR" || exit 1
        "$PIP" install --upgrade pip -q 2>&1 | tail -1
    fi
    ok "Virtual environment created: $("$PYTHON" --version)"
else
    ok "Virtual environment exists: $("$PYTHON" --version)"
fi

# ── Install PET packages ─────────────────────────────────────────────
if [ -n "$ZIP_DIR" ]; then
    bash "${SIMULATORS_DIR}/pet/install.sh" --zip-dir "$ZIP_DIR"
else
    bash "${SIMULATORS_DIR}/pet/install.sh"
fi

# ── Install runsim package ───────────────────────────────────────────
# The extras pull in resdata (reading Eclipse output), matplotlib (figures)
# and the notebook stack, so examples/ and notebooks/ work out of the box.
info "━━━ runsim package ━━━"
if ! "$PYTHON" -c "import runsim, resdata, matplotlib" 2>/dev/null; then
    info "Installing runsim with results/plots/notebooks extras..."
    "$PIP" install -e "${PROJECT_DIR}[results,plots,notebooks]" -q 2>&1 | tail -1
    ok "runsim installed."
else
    ok "runsim already installed."
fi

# ── Jupyter kernel ───────────────────────────────────────────────────
# Registers this venv as the "runsim" kernel, which the notebooks select.
if "$PYTHON" -c "import ipykernel" 2>/dev/null; then
    "$PYTHON" -m ipykernel install --user --name runsim \
        --display-name "runsim (.venv)" >/dev/null 2>&1 \
        && ok "Jupyter kernel 'runsim' registered."
fi

# ── JutulDarcy ───────────────────────────────────────────────────────
if [ "$SKIP_JUTULDARCY" = true ]; then
    info "Skipping JutulDarcy (--skip-jutuldarcy)."
else
    bash "${SIMULATORS_DIR}/jutuldarcy/install.sh"
fi

# ── Container engine + OPM image ─────────────────────────────────────
if [ "$SKIP_CONTAINER" = true ]; then
    info "Skipping container setup (--skip-container)."
else
    info "━━━ OPM container image ━━━"
    ENGINE="$(container_engine)"

    if ! container_ready; then
        container_engine_hint
        warn "Continuing without a container engine -- analytic examples still work."
    else
        ok "Container engine: ${ENGINE} ($("$ENGINE" --version 2>/dev/null | head -1))"
        if ! "$ENGINE" image exists "$OPM_IMAGE" 2>/dev/null \
             && ! "$ENGINE" image inspect "$OPM_IMAGE" &>/dev/null; then
            info "Pulling ${OPM_IMAGE}..."
            "$ENGINE" pull "$OPM_IMAGE"
            ok "Image pulled."
        else
            ok "OPM image already available."
        fi
    fi
fi

# ── flow-docker wrapper ───────────────────────────────────────────────
# The wrapper keeps the historical name `flow-docker` (PET and existing scripts
# look it up by that name) but dispatches to whichever engine is available.
info "━━━ flow-docker wrapper ━━━"
bash "${SIMULATORS_DIR}/opm/write-wrapper.sh"

# ── Done ──────────────────────────────────────────────────────────────
echo ""
ok "Environment ready. Activate with:"
echo "  source ${VENV_DIR}/bin/activate"
echo ""
ok "Or run examples directly with:"
echo "  ./runsim.sh egg                 # Egg model, both simulators"
echo "  ./runsim.sh johansen            # Johansen CO2 models, both simulators"
echo "  ./runsim.sh bench               # every case, timed"
echo "  ./runsim.sh pet --list          # PET data-assimilation / optimization examples"
