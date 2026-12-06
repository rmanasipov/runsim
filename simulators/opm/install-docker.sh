#!/usr/bin/env bash
#
# install-docker.sh -- Install OPM Flow as a container image
#
# Works with Podman (preferred) or Docker. Pulls the OPM releases image,
# writes the `flow-docker` wrapper into the venv, and optionally runs a quick
# validation with SPE1.
#
# Usage:
#   ./simulators/opm/install-docker.sh                    # Install only
#   ./simulators/opm/install-docker.sh --test             # Install + run SPE1 test
#   ./simulators/opm/install-docker.sh --test-all         # Install + run all test cases
#   ./simulators/opm/install-docker.sh --dir /path/to/dir # Use custom opm-repos directory
#
# Environment:
#   RUNSIM_CONTAINER_ENGINE   force `podman` or `docker`
#   RUNSIM_OPM_IMAGE          override the image
#
set -uo pipefail

source "$(cd "$(dirname "$0")/.." && pwd)/common.sh"

OPM_IMAGE="${RUNSIM_OPM_IMAGE:-docker.io/openporousmedia/opmreleases:latest}"
OPM_REPOS_DIR="${PROJECT_ROOT}/opm-repos"  # default: parent directory

RUN_TEST=""

# ── Parse arguments ──────────────────────────────────────────────────
while [ $# -gt 0 ]; do
    case "$1" in
        --test)     RUN_TEST="spe1"; shift ;;
        --test-all) RUN_TEST="all"; shift ;;
        --dir|-d)   OPM_REPOS_DIR="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --test           Install + run SPE1 validation test"
            echo "  --test-all       Install + run all test cases"
            echo "  --dir, -d PATH   Set opm-repos directory (default: ${OPM_REPOS_DIR})"
            exit 0
            ;;
        *) shift ;;
    esac
done

DATA_DIR="${OPM_REPOS_DIR}/opm-data-master"
DATA_ZIP="${OPM_REPOS_DIR}/opm-data-master.zip"

# ── Pre-flight ─────────────────────────────────────────────────────────
info "━━━ OPM container installation ━━━"

if ! container_ready; then
    container_engine_hint
    exit 1
fi
ENGINE="$(container_engine)"
ok "Container engine: ${ENGINE}"

# ── Pull image ─────────────────────────────────────────────────────────
if ! "$ENGINE" image exists "$OPM_IMAGE" 2>/dev/null \
     && ! "$ENGINE" image inspect "$OPM_IMAGE" &>/dev/null; then
    info "Pulling ${OPM_IMAGE}..."
    "$ENGINE" pull "$OPM_IMAGE" || exit 1
    ok "Image pulled."
else
    ok "Image already available."
fi

VERSION=$("$ENGINE" run --rm "$OPM_IMAGE" flow --version 2>/dev/null || echo "unknown")
ok "OPM Flow version: $VERSION"

# ── Create the flow-docker wrapper ────────────────────────────────────
bash "${SIMULATORS_DIR}/opm/write-wrapper.sh"

# ── Download/extract test data ────────────────────────────────────────
if [ ! -d "$DATA_DIR" ]; then
    mkdir -p "${OPM_REPOS_DIR}"
    if [ -f "$DATA_ZIP" ]; then
        info "Extracting test data..."
        unzip -q "$DATA_ZIP" -d "${OPM_REPOS_DIR}"
        ok "Test data extracted."
    else
        info "Downloading opm-data from GitHub..."
        if git clone --depth 1 "https://github.com/OPM/opm-data.git" "$DATA_DIR"; then
            ok "opm-data downloaded."
        else
            warn "Could not download opm-data. Test runs will not work."
        fi
    fi
else
    ok "Test data already present."
fi

# ── Optional test run ─────────────────────────────────────────────────
run_test() {
    local deck="$1"
    local name
    name="$(basename "$deck" .DATA)"
    local outdir="${PROJECT_ROOT}/output/${name}"
    mkdir -p "$outdir"
    info "  Running $name..."
    if "$ENGINE" run --rm -v "$PROJECT_ROOT:$PROJECT_ROOT" -w "$(dirname "$deck")" \
        "$OPM_IMAGE" flow --output-dir="$outdir" "$deck" >/dev/null 2>&1; then
        ok "  $name passed"
        return 0
    else
        err "  $name FAILED"
        return 1
    fi
}

case "$RUN_TEST" in
    spe1)
        echo ""
        info "━━━ Validation: SPE1 ━━━"
        if [ -f "$DATA_DIR/spe1/SPE1CASE1.DATA" ]; then
            run_test "$DATA_DIR/spe1/SPE1CASE1.DATA"
        else
            err "Test data not found. Place opm-data-master/ in $OPM_REPOS_DIR/"
        fi
        ;;
    all)
        echo ""
        info "━━━ Validation: All test cases ━━━"
        FAILED=()
        for deck in \
            "$DATA_DIR/spe1/SPE1CASE1.DATA" \
            "$DATA_DIR/spe3/SPE3CASE1.DATA" \
            "$DATA_DIR/spe9/SPE9.DATA" \
            "$DATA_DIR/norne/NORNE_ATW2013.DATA"; do
            if [ -f "$deck" ]; then
                run_test "$deck" || FAILED+=("$(basename "$deck" .DATA)")
            fi
        done
        echo ""
        if [ ${#FAILED[@]} -eq 0 ]; then
            ok "All tests passed."
        else
            err "Failed: ${FAILED[*]}"
        fi
        ;;
esac

echo ""
ok "OPM container installation complete (engine: ${ENGINE})."
