// SPDX-License-Identifier: GPL-3.0-or-later
/*!
 * \file
 * \brief Rock properties of the reservoir application, read from the Eclipse deck. Porosity and permeability are
 *        multiplied by NTG as an Eclipse simulator does for the pore volume and the lateral transmissibilities;
 *        saturation functions come from SWOF (and SGOF), linearly interpolated as in Eclipse.
 */
#ifndef RUNSIM_DUMUX_SPATIALPARAMS_HH
#define RUNSIM_DUMUX_SPATIALPARAMS_HH

#if HAVE_OPM_GRID
#include <cmath>
#include <memory>
#include <vector>

#include <opm/input/eclipse/Deck/Deck.hpp>

#include <dumux/common/parameters.hh>
#include <dumux/porousmediumflow/fvspatialparamsmp.hh>

#include "saturationfunctions.hh"

namespace RunsimDumux {

/*! \tparam Law TabulatedTwoPMaterialLaw (water-oil) or TabulatedThreePMaterialLaw (water-oil-gas) */
template<class GridGeometry, class Scalar, class Law>
class ReservoirSpatialParams
: public Dumux::FVPorousMediumFlowSpatialParamsMP<GridGeometry, Scalar, ReservoirSpatialParams<GridGeometry, Scalar, Law>>
{
    using GridView = typename GridGeometry::GridView;
    using Element = typename GridView::template Codim<0>::Entity;
    using FVElementGeometry = typename GridGeometry::LocalView;
    using SubControlVolume = typename FVElementGeometry::SubControlVolume;
    using ThisType = ReservoirSpatialParams<GridGeometry, Scalar, Law>;
    using ParentType = Dumux::FVPorousMediumFlowSpatialParamsMP<GridGeometry, Scalar, ThisType>;
    static constexpr int dimWorld = GridView::dimensionworld;
    using GlobalPosition = typename Element::Geometry::GlobalCoordinate;
    using DimWorldMatrix = Dune::FieldMatrix<Scalar, dimWorld, dimWorld>;

    static constexpr Scalar mD = 9.869233e-16;      // 1 millidarcy in m2

public:
    using PermeabilityType = DimWorldMatrix;
    static constexpr bool threePhase = Law::numFluidPhases() == 3;

    ReservoirSpatialParams(std::shared_ptr<const GridGeometry> gridGeometry, std::shared_ptr<const Opm::Deck> deck)
    : ParentType(gridGeometry)
    {
        const auto data = [&] (const char* name, bool required) {
            if (!deck->hasKeyword(name)) {
                if (required)
                    DUNE_THROW(Dune::InvalidStateException, std::string("the deck has no ") + name);
                return std::vector<double>();
            }
            return (*deck)[deck->index(name)[0]].getRawDoubleData();
        };
        const auto& globalCell = this->gridGeometry().gridView().grid().globalCell();
        const auto poro = data("PORO", true);
        const auto permx = data("PERMX", true);
        auto permy = data("PERMY", false);
        auto permz = data("PERMZ", false);
        const auto ntg = data("NTG", false);
        if (permy.empty()) permy = permx;
        if (permz.empty()) { permz = permx; for (auto& v : permz) v *= 0.1; }

        const auto n = globalCell.size();
        porosity0_.resize(n); permX_.resize(n); permY_.resize(n); permZ_.resize(n);
        for (std::size_t e = 0; e < n; ++e) {
            const auto g = globalCell[e];
            const double f = ntg.empty() ? 1.0 : ntg[g];
            porosity0_[e] = poro[g]*f;
            permX_[e] = permx[g]*f*mD;
            permY_[e] = permy[g]*f*mD;
            permZ_[e] = permz[g]*mD;
        }

        rockPRef_ = Dumux::getParam<Scalar>("SpatialParams.RockReferencePressure");
        rockC_ = Dumux::getParam<Scalar>("SpatialParams.RockCompressibility");
        using V = std::vector<Scalar>;
        const auto sw = Dumux::getParam<V>("SpatialParams.SwData");
        const auto krw = Dumux::getParam<V>("SpatialParams.KrwData");
        const auto krow = Dumux::getParam<V>("SpatialParams.KrnData");
        const auto pcow = Dumux::getParam<V>("SpatialParams.PcData");
        if constexpr (threePhase) {
            law_ = std::make_shared<Law>(sw, krw, krow, pcow,
                                         Dumux::getParam<V>("SpatialParams.SgData"), Dumux::getParam<V>("SpatialParams.KrgData"),
                                         Dumux::getParam<V>("SpatialParams.KrogData"), Dumux::getParam<V>("SpatialParams.PcgData"));
        }
        else
            law_ = std::make_shared<Law>(sw, pcow, krw, krow);
    }

    template<class ElementSolution>
    PermeabilityType permeability(const Element&, const SubControlVolume& scv, const ElementSolution&) const
    {
        const auto e = scv.elementIndex();
        PermeabilityType K(0);
        K[0][0] = permX_[e];
        K[1][1] = permY_[e];
        K[2][2] = permZ_[e];
        return K;
    }

    //! rock compressibility: phi = phi0 exp(c (p - pRef)), p the first primary variable (the wetting or gas pressure)
    template<class ElementSolution>
    Scalar porosity(const Element&, const SubControlVolume& scv, const ElementSolution& elemSol) const
    {
        const auto p = elemSol[0][0];
        return porosity0_[scv.elementIndex()]*std::exp(rockC_*(p - rockPRef_));
    }

    template<class ElementSolution>
    auto fluidMatrixInteraction(const Element&, const SubControlVolume&, const ElementSolution&) const
    { return Dumux::makeFluidMatrixInteraction(*law_); }

    template<class FluidSystem>
    int wettingPhaseAtPos(const GlobalPosition&) const
    { return FluidSystem::phase0Idx; }

    //! capillary pressure po - pw at a water saturation
    Scalar pcOilWater(Scalar sw) const
    {
        if constexpr (threePhase) return law_->pcnw(sw, 0.0);
        else return law_->pc(sw);
    }
    //! capillary pressure pg - po at a gas saturation (three-phase only)
    Scalar pcGasOil(Scalar sg) const
    {
        if constexpr (threePhase) return law_->pcgn(0.0, 1.0 - sg);
        else return 0.0;
    }

private:
    std::shared_ptr<Law> law_;
    std::vector<Scalar> porosity0_, permX_, permY_, permZ_;
    Scalar rockPRef_, rockC_;
};

} // end namespace RunsimDumux

#else
#warning "The opm-grid module is needed to use this class!"
#endif

#endif
