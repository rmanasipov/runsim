// SPDX-License-Identifier: GPL-3.0-or-later
/*!
 * \file
 * \brief Reservoir problem (two or three phases): no-flow boundaries, gravity along z (depth), initial state and
 *        wells from the Eclipse deck / input file.
 */
#ifndef RUNSIM_DUMUX_PROBLEM_HH
#define RUNSIM_DUMUX_PROBLEM_HH

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <opm/input/eclipse/Deck/Deck.hpp>

#include <dumux/common/properties.hh>
#include <dumux/common/parameters.hh>
#include <dumux/common/boundarytypes.hh>
#include <dumux/common/numeqvector.hh>
#include <dumux/porousmediumflow/problem.hh>

#include "wells.hh"

namespace RunsimDumux {

template<class TypeTag>
class ReservoirProblem : public Dumux::PorousMediumFlowProblem<TypeTag>
{
    using ParentType = Dumux::PorousMediumFlowProblem<TypeTag>;
    using Scalar = Dumux::GetPropType<TypeTag, Dumux::Properties::Scalar>;
    using FluidSystem = Dumux::GetPropType<TypeTag, Dumux::Properties::FluidSystem>;
    using PrimaryVariables = Dumux::GetPropType<TypeTag, Dumux::Properties::PrimaryVariables>;
    using ElementVolumeVariables = typename Dumux::GetPropType<TypeTag, Dumux::Properties::GridVolumeVariables>::LocalView;
    using GridGeometry = Dumux::GetPropType<TypeTag, Dumux::Properties::GridGeometry>;
    using GridView = typename GridGeometry::GridView;
    using Element = typename GridView::template Codim<0>::Entity;
    using FVElementGeometry = typename GridGeometry::LocalView;
    using SubControlVolumeFace = typename FVElementGeometry::SubControlVolumeFace;
    using SubControlVolume = typename FVElementGeometry::SubControlVolume;
    using GlobalPosition = typename Element::Geometry::GlobalCoordinate;
    using BoundaryTypes = Dumux::BoundaryTypes<Dumux::GetPropType<TypeTag, Dumux::Properties::ModelTraits>::numEq()>;
    using NumEqVector = Dumux::NumEqVector<PrimaryVariables>;
    using Indices = typename Dumux::GetPropType<TypeTag, Dumux::Properties::ModelTraits>::Indices;

    static constexpr int numPhases = FluidSystem::numPhases;        // 2: water, oil;  3: water, oil, gas
    static constexpr bool threePhase = numPhases == 3;

public:
    ReservoirProblem(std::shared_ptr<const GridGeometry> gridGeometry,
                     std::shared_ptr<typename ParentType::SpatialParams> spatialParams,
                     std::shared_ptr<const Opm::Deck> deck)
    : ParentType(gridGeometry, spatialParams)
    {
        gravity_ = {0.0, 0.0, g_};          // z is depth in a corner-point grid
        surface_.rho = {Dumux::getParamFromGroup<Scalar>("0", "Component.SurfaceDensity"),
                        Dumux::getParamFromGroup<Scalar>("1", "Component.SurfaceDensity"), 1.0};
        if constexpr (threePhase)
            surface_.rho[G] = Dumux::getParamFromGroup<Scalar>("2", "Component.SurfaceDensity");
        readInitial_(*deck);
        readWells_();
    }

    BoundaryTypes boundaryTypes(const Element&, const SubControlVolumeFace&) const
    {
        BoundaryTypes bcTypes;
        bcTypes.setAllNeumann();            // closed reservoir
        return bcTypes;
    }

    NumEqVector neumannAtPos(const GlobalPosition&) const
    { return NumEqVector(0.0); }

    const GlobalPosition& gravity() const
    { return gravity_; }

    //! initial state per cell, from the deck's PRESSURE (oil pressure), SWAT and SGAS
    template<class Entity>
    PrimaryVariables initial(const Entity& entity) const
    { return initial_[this->gridGeometry().elementMapper().index(entity)]; }

    //! well source terms [kg/(m3 s)], implicit in the cell's own state
    NumEqVector source(const Element& element, const FVElementGeometry&, const ElementVolumeVariables& elemVolVars,
                       const SubControlVolume& scv) const
    {
        NumEqVector q(0.0);
        const auto it = cellWells_.find(static_cast<int>(scv.elementIndex()));
        if (it == cellWells_.end())
            return q;
        const auto& vv = elemVolVars[scv];
        const Scalar volume = element.geometry().volume();
        for (const auto& [wellIdx, connIdx] : it->second) {
            const auto& w = wells_[wellIdx];
            if (!w.control.open)
                continue;
            if (w.rateForm) {                       // the target, shared out over the connections: independent of this cell's unknowns
                for (int ph = 0; ph < numPhases; ++ph)
                    q[ph] += (w.injector ? 1.0 : -1.0)*w.fixed[connIdx][ph]/volume;
                continue;
            }
            const Scalar wi = w.connections[connIdx].wi;
            const Scalar po = vv.pressure(O) - head_(w, connIdx);
            if (w.injector) {
                Scalar lam = 0.0;
                for (int ph = 0; ph < numPhases; ++ph)
                    lam += vv.mobility(ph);
                const int inj = w.control.injPhase;
                q[inj] += std::max(wi*lam*vv.density(inj)*(w.bhp - po), Scalar(0))/volume;
            }
            else {
                const Scalar dp = std::max(po - w.bhp, Scalar(0));
                for (int ph = 0; ph < numPhases; ++ph)
                    q[ph] -= wi*vv.mobility(ph)*vv.density(ph)*dp/volume;
            }
        }
        return q;
    }

    // ── wells ────────────────────────────────────────────────────────────────

    //! apply the control events whose time has come (time within a relative tolerance)
    void applyEvents(Scalar time)
    {
        while (nextEvent_ < events_.size() && events_[nextEvent_].time <= time*(1.0 + 1e-9) + 1e-6) {
            const auto& ev = events_[nextEvent_++];
            for (auto& w : wells_)
                if (w.name == ev.well)
                    w.control = ev.control;
        }
    }

    //! operating BHP of every open well from the given state
    template<class GridVariables, class SolutionVector>
    void updateWells(const GridVariables& gridVariables, const SolutionVector& x)
    {
        for (auto& w : wells_) {
            if (!w.control.open)
                continue;
            auto cells = cellStates_(w, gridVariables, x);
            w.rhoWellbore = wellboreDensity(w, cells);
            applyHead_(w, cells);
            const auto sol = solveBhp(w, cells, surface_);
            w.bhp = sol.bhp;
            w.rateForm = (w.control.mode != "BHP") && !sol.limited;
            if (w.rateForm)
                w.fixed = rateShares(w, cells, surface_);
        }
    }

    //! rates of the accepted step at the new state, and cumulative totals
    template<class GridVariables, class SolutionVector>
    void accumulate(Scalar dt, const GridVariables& gridVariables, const SolutionVector& x)
    {
        updateWells(gridVariables, x);              // the wells as the end-of-step state sees them
        for (auto& w : wells_) {
            if (!w.control.open) {
                w.q = PhaseArray{};
                continue;
            }
            auto cells = cellStates_(w, gridVariables, x);
            applyHead_(w, cells);
            w.q = surfaceRates(w, cells, surface_);
            for (int ph = 0; ph < NPH; ++ph)
                w.cum[ph] += w.q[ph]*dt;
        }
    }

    //! write one report: cell state file and a block of well rows (rates averaged since the previous report)
    template<class GridVariables, class SolutionVector>
    void writeReport(int index, Scalar time, const GridVariables& gridVariables, const SolutionVector& x)
    {
        const auto& gg = this->gridGeometry();
        const auto& globalCell = gg.gridView().grid().globalCell();
        {
            std::ofstream out(outputDir_() + "/state_" + std::to_string(index) + ".txt");
            out << std::setprecision(10);
            auto fvGeometry = localView(gg);
            auto elemVolVars = localView(gridVariables.curGridVolVars());
            for (const auto& element : elements(gg.gridView())) {
                fvGeometry.bindElement(element);
                elemVolVars.bindElement(element, fvGeometry, x);
                const auto& vv = elemVolVars[*scvs(fvGeometry).begin()];
                out << globalCell[gg.elementMapper().index(element)] << ' ' << vv.pressure(O) << ' ' << vv.saturation(W) << ' '
                    << (threePhase ? vv.saturation(G) : 0.0) << '\n';
            }
        }
        writeFluxes_(index, gridVariables, x);
        std::ofstream out(outputDir_() + "/wells.txt", std::ios::app);
        out << std::setprecision(10);
        const Scalar span = std::max(time - lastReport_, Scalar(1e-30));
        for (auto& w : wells_) {
            out << index << ' ' << time << ' ' << w.name << ' ' << (w.injector ? "injector" : "producer") << ' '
                << (w.control.open ? w.bhp : 0.0);
            for (int ph = 0; ph < NPH; ++ph)                        // average surface rates since the last report: water, oil, gas
                out << ' ' << (w.cum[ph] - w.markCum[ph])/span;
            out << '\n';
            w.markCum = w.cum;
        }
        lastReport_ = time;
    }

    std::size_t numWells() const { return wells_.size(); }

private:
    //! flux_<n>.txt: one line per connection between two cells, written once from the lower element index:
    //! "cellA cellB qWater qOil [qGas]" with Cartesian cell numbers and the phase volume flux at reservoir conditions
    //! [m3/s], positive from A to B (the mobility-weighted Darcy flux of the TPFA scheme, upwinded as in the simulation)
    template<class GridVariables, class SolutionVector>
    void writeFluxes_(int index, const GridVariables& gridVariables, const SolutionVector& x) const
    {
        using FluxVariables = Dumux::GetPropType<TypeTag, Dumux::Properties::FluxVariables>;
        const auto& gg = this->gridGeometry();
        const auto& globalCell = gg.gridView().grid().globalCell();
        std::ofstream out(outputDir_() + "/flux_" + std::to_string(index) + ".txt");
        out << std::setprecision(10);
        auto fvGeometry = localView(gg);
        auto elemVolVars = localView(gridVariables.curGridVolVars());
        auto elemFluxVars = localView(gridVariables.gridFluxVarsCache());
        for (const auto& element : elements(gg.gridView())) {
            fvGeometry.bind(element);
            elemVolVars.bind(element, fvGeometry, x);
            elemFluxVars.bind(element, fvGeometry, elemVolVars);
            const auto inside = gg.elementMapper().index(element);
            for (const auto& scvf : scvfs(fvGeometry)) {
                if (scvf.boundary())
                    continue;
                const auto outside = scvf.outsideScvIdx();
                if (outside < inside)                                   // each connection once
                    continue;
                FluxVariables fluxVars;
                fluxVars.init(*this, element, fvGeometry, elemVolVars, scvf, elemFluxVars);
                out << globalCell[inside] << ' ' << globalCell[outside];
                for (int ph = 0; ph < numPhases; ++ph) {
                    const auto mobility = [ph] (const auto& volVars) { return volVars.mobility(ph); };
                    out << ' ' << fluxVars.advectiveFlux(ph, mobility);
                }
                out << '\n';
            }
        }
    }

    static std::string outputDir_()
    { return Dumux::getParam<std::string>("Output.Directory", "."); }

    void readInitial_(const Opm::Deck& deck)
    {
        const auto data = [&] (const char* name) {
            if (!deck.hasKeyword(name))
                DUNE_THROW(Dune::InvalidStateException, std::string("the deck has no ") + name);
            return deck[deck.index(name)[0]].getRawDoubleData();
        };
        const auto pressure = data("PRESSURE");
        const auto swat = data("SWAT");
        const auto sgas = threePhase ? data("SGAS") : std::vector<double>();
        const Scalar toBar = Dumux::getParam<Scalar>("Deck.PressureToBar", 1.0);    // PRESSURE is read raw, in the deck's units
        const auto& globalCell = this->gridGeometry().gridView().grid().globalCell();
        initial_.resize(globalCell.size());
        const auto& params = this->spatialParams();
        for (std::size_t e = 0; e < globalCell.size(); ++e) {
            const Scalar sw = swat[globalCell[e]];
            const Scalar po = pressure[globalCell[e]]*toBar*1e5;     // the deck's unit -> bar -> Pa
            if constexpr (threePhase) {
                const Scalar sg = sgas[globalCell[e]];
                initial_[e][Indices::pressureIdx] = po + params.pcGasOil(sg);     // the primary pressure is the gas pressure
                initial_[e][Indices::swIdx] = sw;
                initial_[e][Indices::snIdx] = 1.0 - sw - sg;                      // the primary saturations are water and oil
            }
            else {
                initial_[e][Indices::pressureIdx] = po - params.pcOilWater(sw);   // p_w = p_o - p_c
                initial_[e][Indices::saturationIdx] = 1.0 - sw;                   // the primary saturation is the non-wetting one
            }
        }
    }

    void readWells_()
    {
        using V = std::vector<Scalar>;
        const auto names = Dumux::getParam<std::vector<std::string>>("Wells.Names", std::vector<std::string>());
        const auto& gg = this->gridGeometry();
        const auto& globalCell = gg.gridView().grid().globalCell();
        std::map<int, int> elementOfGlobal;
        for (std::size_t e = 0; e < globalCell.size(); ++e)
            elementOfGlobal[globalCell[e]] = static_cast<int>(e);

        for (const auto& name : names) {
            const std::string group = "Wells." + name;
            Well w;
            w.name = name;
            w.injector = Dumux::getParam<std::string>(group + ".Type") == "injector";
            const auto cells = Dumux::getParam<std::vector<int>>(group + ".Cells");
            const auto wis = Dumux::getParam<V>(group + ".WI");
            const auto depths = Dumux::getParam<V>(group + ".Depth");
            for (std::size_t k = 0; k < cells.size(); ++k) {
                const auto it = elementOfGlobal.find(cells[k]);
                if (it == elementOfGlobal.end())
                    DUNE_THROW(Dune::InvalidStateException, "well " << name << " is connected to inactive cell " << cells[k]);
                w.connections.push_back({it->second, wis[k], depths[k]});
            }
            w.refDepth = Dumux::getParam<Scalar>(group + ".RefDepth");
            w.control.open = false;     // closed until its first control event
            wells_.push_back(std::move(w));
        }
        for (std::size_t w = 0; w < wells_.size(); ++w)
            for (std::size_t k = 0; k < wells_[w].connections.size(); ++k)
                cellWells_[wells_[w].connections[k].element].push_back({static_cast<int>(w), static_cast<int>(k)});

        const auto times = Dumux::getParam<V>("Events.Time", V());
        const auto evWell = Dumux::getParam<std::vector<std::string>>("Events.Well", std::vector<std::string>());
        const auto evStatus = Dumux::getParam<std::vector<std::string>>("Events.Status", std::vector<std::string>());
        const auto evMode = Dumux::getParam<std::vector<std::string>>("Events.Mode", std::vector<std::string>());
        const auto evPhase = Dumux::getParam<std::vector<std::string>>("Events.Phase", std::vector<std::string>());
        const auto evTarget = Dumux::getParam<V>("Events.Target", V());
        const auto evLimit = Dumux::getParam<V>("Events.BhpLimit", V());
        for (std::size_t i = 0; i < times.size(); ++i) {
            Event ev;
            ev.time = times[i];
            ev.well = evWell[i];
            ev.control.open = (evStatus[i] == "OPEN");
            ev.control.mode = evMode[i];
            ev.control.target = evTarget[i];
            ev.control.bhpLimit = evLimit[i];
            ev.control.injPhase = (i < evPhase.size() && evPhase[i] == "GAS") ? G : W;
            if (ev.control.injPhase == G && !threePhase)
                DUNE_THROW(Dune::InvalidStateException, "gas injection needs the three-phase application");
            events_.push_back(std::move(ev));
        }
        for (auto& w : wells_)
            for (const auto& ev : events_)
                if (ev.well == w.name && w.injector)
                    w.control.injPhase = ev.control.injPhase;       // an injector keeps its phase before its first event
    }

    //! wellbore head between the reference depth and a connection [Pa]
    Scalar head_(const Well& w, int connIdx) const
    { return w.rhoWellbore*g_*(w.connections[connIdx].depth - w.refDepth); }

    //! express the cell pressures relative to the BHP's reference depth
    void applyHead_(const Well& w, std::vector<CellState>& cells) const
    {
        for (std::size_t k = 0; k < cells.size(); ++k)
            cells[k].pOil -= head_(w, static_cast<int>(k));
    }

    template<class GridVariables, class SolutionVector>
    std::vector<CellState> cellStates_(const Well& w, const GridVariables& gridVariables, const SolutionVector& x) const
    {
        const auto& gg = this->gridGeometry();
        std::vector<CellState> out;
        out.reserve(w.connections.size());
        auto fvGeometry = localView(gg);
        auto elemVolVars = localView(gridVariables.curGridVolVars());
        for (const auto& c : w.connections) {
            const auto element = gg.element(c.element);
            fvGeometry.bindElement(element);
            elemVolVars.bindElement(element, fvGeometry, x);
            const auto& vv = elemVolVars[*scvs(fvGeometry).begin()];
            CellState st{vv.pressure(O), {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
            for (int ph = 0; ph < numPhases; ++ph) {
                st.lam[ph] = vv.mobility(ph);
                st.rho[ph] = vv.density(ph);
            }
            out.push_back(st);
        }
        return out;
    }

    static constexpr Scalar g_ = 9.80665;   // as in Eclipse
    GlobalPosition gravity_;
    Surface surface_;
    std::vector<PrimaryVariables> initial_;
    std::vector<Well> wells_;
    std::map<int, std::vector<std::pair<int, int>>> cellWells_;      //!< element -> (well index, connection index)
    std::vector<Event> events_;
    std::size_t nextEvent_ = 0;
    Scalar lastReport_ = 0.0;
};

} // end namespace RunsimDumux

#endif
