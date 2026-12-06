// SPDX-License-Identifier: GPL-3.0-or-later
/*!
 * \file
 * \brief runsim_dumux_wo / runsim_dumux_wog: a water-oil (or water-oil-gas) reservoir simulation on an Eclipse
 *        corner-point (or block) grid.
 *
 *   runsim_dumux_wo params.input
 *
 * The input file (written by runsim_adapters.dumux) names the deck (Grid.File), the fluid and rock tables, the
 * wells and their control events, and the report times. Per report it writes state_<n>.txt (one line per active
 * cell: Cartesian cell index, oil pressure [Pa], water saturation, gas saturation) and appends well rows to wells.txt.
 */
#include <config.h>

#include <iostream>
#include <memory>
#include <vector>

#include <dune/common/parallel/mpihelper.hh>

#include <dumux/common/initialize.hh>
#include <dumux/common/properties.hh>
#include <dumux/common/parameters.hh>
#include <dumux/common/dumuxmessage.hh>

#include <dumux/linear/istlsolvers.hh>
#include <dumux/linear/linearalgebratraits.hh>
#include <dumux/linear/linearsolvertraits.hh>
#include <dumux/nonlinear/newtonsolver.hh>

#include <dumux/assembly/fvassembler.hh>

#include <dumux/io/grid/cpgridmanager.hh>
#include <dumux/io/format.hh>

#include "properties.hh"
#include "wellnewton.hh"

int main(int argc, char** argv)
{
    using namespace Dumux;
#if RUNSIM_THREE_PHASE
    using TypeTag = Properties::TTag::ThreePhaseReservoir;
#else
    using TypeTag = Properties::TTag::WaterOilReservoir;
#endif

    Dumux::initialize(argc, argv);
    Parameters::init(argc, argv);

    CpGridManager gridManager;
    gridManager.init();
    const auto& leafGridView = gridManager.grid().leafGridView();
    std::cout << Fmt::format("Initialized cornerpoint grid with {} elements\n", leafGridView.size(0)) << std::flush;

    using GridGeometry = GetPropType<TypeTag, Properties::GridGeometry>;
    auto gridGeometry = std::make_shared<GridGeometry>(leafGridView);

    using Problem = GetPropType<TypeTag, Properties::Problem>;
    auto spatialParams = std::make_shared<typename Problem::SpatialParams>(gridGeometry, gridManager.getDeck());
    auto problem = std::make_shared<Problem>(gridGeometry, spatialParams, gridManager.getDeck());

    using SolutionVector = GetPropType<TypeTag, Properties::SolutionVector>;
    SolutionVector x(gridGeometry->numDofs());
    problem->applyInitialSolution(x);
    auto xOld = x;

    using GridVariables = GetPropType<TypeTag, Properties::GridVariables>;
    auto gridVariables = std::make_shared<GridVariables>(problem, gridGeometry);
    gridVariables->init(x);

    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    const auto reports = getParam<std::vector<Scalar>>("Report.Times");
    const auto maxDt = getParam<Scalar>("TimeLoop.MaxTimeStepSize");
    auto dt = getParam<Scalar>("TimeLoop.DtInitial");

    auto timeLoop = std::make_shared<CheckPointTimeLoop<Scalar>>(0, dt, reports.back());
    timeLoop->setMaxTimeStepSize(maxDt);
    for (const auto t : reports)
        timeLoop->setCheckPoint(t);

    using Assembler = FVAssembler<TypeTag, DiffMethod::numeric>;
    auto assembler = std::make_shared<Assembler>(problem, gridGeometry, gridVariables, timeLoop, xOld);
    using LinearSolver = AMGBiCGSTABIstlSolver<LinearSolverTraits<GridGeometry>,
                                               LinearAlgebraTraitsFromAssembler<Assembler>>;
    auto linearSolver = std::make_shared<LinearSolver>(leafGridView, gridGeometry->dofMapper());
    using NewtonSolver = RunsimDumux::WellNewtonSolver<Assembler, LinearSolver>;
    NewtonSolver nonLinearSolver(assembler, linearSolver);
    nonLinearSolver.onIteration([&] (const SolutionVector& iterate) { problem->updateWells(*gridVariables, iterate); });

    problem->applyEvents(0.0);
    std::size_t nextReport = 0;
    timeLoop->start(); do
    {
        problem->updateWells(*gridVariables, x);
        nonLinearSolver.solve(x, *timeLoop);

        xOld = x;
        gridVariables->advanceTimeStep();
        problem->accumulate(timeLoop->timeStepSize(), *gridVariables, x);
        timeLoop->advanceTimeStep();

        while (nextReport < reports.size() && timeLoop->time() >= reports[nextReport]*(1.0 - 1e-9) - 1e-6) {
            problem->writeReport(static_cast<int>(nextReport) + 1, timeLoop->time(), *gridVariables, x);
            ++nextReport;
            std::cout << Fmt::format("Report step {}/{}: t = {:.3f} days\n", nextReport, reports.size(), timeLoop->time()/86400.0)
                      << std::flush;
            problem->applyEvents(timeLoop->time());
        }

        timeLoop->setTimeStepSize(nonLinearSolver.suggestTimeStepSize(timeLoop->timeStepSize()));
    } while (!timeLoop->finished());

    nonLinearSolver.report();
    Parameters::print();
    return 0;
}
