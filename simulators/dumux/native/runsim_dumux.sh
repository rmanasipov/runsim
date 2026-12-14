#!/bin/sh
# Start the two- or three-phase application, whichever the input file asks for ([Deck] Phases = 2|3).
case "$(grep -m1 '^Phases' "$1" 2>/dev/null)" in
  *3*) exec /opt/runsim/bin/runsim_dumux_wog "$@" ;;
  *)   exec /opt/runsim/bin/runsim_dumux_wo "$@" ;;
esac
