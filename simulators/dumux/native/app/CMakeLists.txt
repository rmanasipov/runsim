# Reservoir applications: Eclipse deck in, per-report-step cell states and well rates out.
#   runsim_dumux_wo   water-oil
#   runsim_dumux_wog  water-oil-gas (immiscible: no dissolved gas)
if(HAVE_OPM_GRID)
  add_executable(runsim_dumux_wo main.cc)
  target_compile_definitions(runsim_dumux_wo PUBLIC HAVE_ECL_INPUT=1 RUNSIM_THREE_PHASE=0)
  add_executable(runsim_dumux_wog main.cc)
  target_compile_definitions(runsim_dumux_wog PUBLIC HAVE_ECL_INPUT=1 RUNSIM_THREE_PHASE=1)
else()
  message(WARNING "opm-grid not found: the DuMux reservoir applications are not built")
endif()
