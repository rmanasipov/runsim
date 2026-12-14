// SPDX-License-Identifier: GPL-3.0-or-later
/*!
 * \file
 * \brief Type tags of the reservoir applications: cell-centred TPFA flow on a CpGrid, water-oil (two-phase) or
 *        water-oil-gas (three-phase, immiscible: gas does not dissolve in the oil).
 */
#ifndef RUNSIM_DUMUX_PROPERTIES_HH
#define RUNSIM_DUMUX_PROPERTIES_HH

#if HAVE_OPM_GRID
#include <opm/grid/CpGrid.hpp>

#include <dumux/discretization/cctpfa.hh>
#include <dumux/porousmediumflow/2p/model.hh>
#include <dumux/porousmediumflow/3p/model.hh>
#include <dumux/material/fluidsystems/1pgas.hh>
#include <dumux/material/fluidsystems/1pliquid.hh>
#include <dumux/material/fluidsystems/2pimmiscible.hh>
#include <dumux/material/fluidsystems/3pimmiscible.hh>

#include "deckgas.hh"
#include "deckliquid.hh"
#include "problem.hh"
#include "spatialparams.hh"

namespace Dumux::Properties {

namespace TTag {
struct WaterOilReservoir { using InheritsFrom = std::tuple<CCTpfaModel, TwoP>; };
struct ThreePhaseReservoir { using InheritsFrom = std::tuple<CCTpfaModel, ThreeP>; };
} // end namespace TTag

#define RUNSIM_COMMON_PROPERTIES(TAG) \
template<class TypeTag> struct Grid<TypeTag, TTag::TAG> { using type = Dune::CpGrid; }; \
template<class TypeTag> struct Problem<TypeTag, TTag::TAG> { using type = RunsimDumux::ReservoirProblem<TypeTag>; }; \
template<class TypeTag> struct EnableGridVolumeVariablesCache<TypeTag, TTag::TAG> { static constexpr bool value = false; }; \
template<class TypeTag> struct EnableGridFluxVariablesCache<TypeTag, TTag::TAG> { static constexpr bool value = false; }; \
template<class TypeTag> struct EnableGridGeometryCache<TypeTag, TTag::TAG> { static constexpr bool value = false; };

RUNSIM_COMMON_PROPERTIES(WaterOilReservoir)
RUNSIM_COMMON_PROPERTIES(ThreePhaseReservoir)

template<class TypeTag>
struct FluidSystem<TypeTag, TTag::WaterOilReservoir>
{
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    using WettingPhase = FluidSystems::OnePLiquid<Scalar, RunsimDumux::DeckLiquid<0, Scalar>>;
    using NonwettingPhase = FluidSystems::OnePLiquid<Scalar, RunsimDumux::DeckLiquid<1, Scalar>>;
    using type = FluidSystems::TwoPImmiscible<Scalar, WettingPhase, NonwettingPhase>;
};

template<class TypeTag>
struct FluidSystem<TypeTag, TTag::ThreePhaseReservoir>
{
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    using Water = FluidSystems::OnePLiquid<Scalar, RunsimDumux::DeckLiquid<0, Scalar>>;
    using Oil = FluidSystems::OnePLiquid<Scalar, RunsimDumux::DeckLiquid<1, Scalar>>;
    using Gas = FluidSystems::OnePGas<Scalar, RunsimDumux::DeckGas<2, Scalar>>;
    using type = FluidSystems::ThreePImmiscible<Scalar, Water, Oil, Gas>;
};

template<class TypeTag>
struct SpatialParams<TypeTag, TTag::WaterOilReservoir>
{
private:
    using GridGeometry = GetPropType<TypeTag, Properties::GridGeometry>;
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
public:
    using type = RunsimDumux::ReservoirSpatialParams<GridGeometry, Scalar, RunsimDumux::TabulatedTwoPMaterialLaw<Scalar>>;
};

template<class TypeTag>
struct SpatialParams<TypeTag, TTag::ThreePhaseReservoir>
{
private:
    using GridGeometry = GetPropType<TypeTag, Properties::GridGeometry>;
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
public:
    using type = RunsimDumux::ReservoirSpatialParams<GridGeometry, Scalar, RunsimDumux::TabulatedThreePMaterialLaw<Scalar>>;
};

#undef RUNSIM_COMMON_PROPERTIES
} // end namespace Dumux::Properties

#else
#warning "The opm-grid module is needed to use this class!"
#endif

#endif
