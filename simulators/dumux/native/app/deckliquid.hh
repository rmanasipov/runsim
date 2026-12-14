// SPDX-License-Identifier: GPL-3.0-or-later
/*!
 * \file
 * \brief A slightly compressible liquid described the way an Eclipse deck describes it (PVTW / PVCDO):
 *        density = surfaceDensity / Bref * exp(c * (p - pRef)), constant viscosity.
 *
 * Parameters come from the input file, group "<id>" (0 = water, 1 = oil), section [<id>.Component]:
 *   Name, MolarMass, SurfaceDensity [kg/m3], FormationVolumeFactor, Compressibility [1/Pa],
 *   ReferencePressure [Pa], LiquidDynamicViscosity [Pa s].
 */
#ifndef RUNSIM_DUMUX_DECKLIQUID_HH
#define RUNSIM_DUMUX_DECKLIQUID_HH

#include <cmath>
#include <string>

#include <dumux/common/parameters.hh>
#include <dumux/material/components/base.hh>
#include <dumux/material/components/liquid.hh>

namespace RunsimDumux {

template<int id, class Scalar>
class DeckLiquid
: public Dumux::Components::Base<Scalar, DeckLiquid<id, Scalar>>
, public Dumux::Components::Liquid<Scalar, DeckLiquid<id, Scalar>>
{
    static Scalar param_(const char* key)
    { return Dumux::getParamFromGroup<Scalar>(std::to_string(id), key); }

public:
    static constexpr bool gasIsCompressible() { return false; }
    static constexpr bool liquidIsCompressible() { return true; }
    static constexpr bool liquidViscosityIsConstant() { return true; }

    static const std::string& name()
    {
        static const std::string name = Dumux::getParamFromGroup<std::string>(std::to_string(id), "Component.Name", "liquid");
        return name;
    }

    static Scalar molarMass()
    {
        static const Scalar molarMass = Dumux::getParamFromGroup<Scalar>(std::to_string(id), "Component.MolarMass", 0.1);
        return molarMass;
    }

    static Scalar liquidDensity(Scalar temperature, Scalar pressure)
    {
        static const Scalar rhoSurface = param_("Component.SurfaceDensity");
        static const Scalar bRef = param_("Component.FormationVolumeFactor");
        static const Scalar pRef = param_("Component.ReferencePressure");
        static const Scalar c = param_("Component.Compressibility");
        return rhoSurface/bRef*std::exp(c*(pressure - pRef));
    }

    static Scalar liquidMolarDensity(Scalar temperature, Scalar pressure)
    { return liquidDensity(temperature, pressure)/molarMass(); }

    static Scalar liquidViscosity(Scalar temperature, Scalar pressure)
    {
        static const Scalar mu = param_("Component.LiquidDynamicViscosity");
        return mu;
    }
};

} // end namespace RunsimDumux

#endif
