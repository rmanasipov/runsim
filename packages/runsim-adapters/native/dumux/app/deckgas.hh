// SPDX-License-Identifier: GPL-3.0-or-later
/*!
 * \file
 * \brief A dry gas described by an Eclipse PVDG table: density = surfaceDensity / Bg(p), viscosity(p).
 *        1/Bg and the viscosity are interpolated linearly in pressure, extrapolated with the end slopes.
 *
 * Parameters (group "<id>", section [<id>.Component]): Name, MolarMass, SurfaceDensity [kg/m3],
 * PressureData [Pa], BgData [rm3/sm3], ViscosityData [Pa s].
 */
#ifndef RUNSIM_DUMUX_DECKGAS_HH
#define RUNSIM_DUMUX_DECKGAS_HH

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <dumux/common/parameters.hh>
#include <dumux/material/components/base.hh>
#include <dumux/material/components/gas.hh>

namespace RunsimDumux {

template<int id, class Scalar>
class DeckGas
: public Dumux::Components::Base<Scalar, DeckGas<id, Scalar>>
, public Dumux::Components::Gas<Scalar, DeckGas<id, Scalar>>
{
    struct Tables
    {
        std::vector<Scalar> p, binv, mu;
        Scalar rhoSurface;
    };

    static const Tables& tables_()
    {
        static const Tables t = [] {
            using V = std::vector<Scalar>;
            const auto group = std::to_string(id);
            Tables out;
            out.p = Dumux::getParamFromGroup<V>(group, "Component.PressureData");
            const auto bg = Dumux::getParamFromGroup<V>(group, "Component.BgData");
            out.mu = Dumux::getParamFromGroup<V>(group, "Component.ViscosityData");
            out.rhoSurface = Dumux::getParamFromGroup<Scalar>(group, "Component.SurfaceDensity");
            for (const auto b : bg)
                out.binv.push_back(1.0/b);
            return out;
        }();
        return t;
    }

    static Scalar interpolate_(const std::vector<Scalar>& x, const std::vector<Scalar>& y, Scalar at)
    {
        const std::size_t n = x.size();
        std::size_t i = std::upper_bound(x.begin(), x.end(), at) - x.begin();
        i = std::min<std::size_t>(std::max<std::size_t>(i, 1), n - 1) - 1;      // segment [i, i+1], end segments extrapolate
        return y[i] + (y[i + 1] - y[i])/(x[i + 1] - x[i])*(at - x[i]);
    }

public:
    static constexpr bool gasIsCompressible() { return true; }
    static constexpr bool gasViscosityIsConstant() { return false; }
    static constexpr bool gasIsIdeal() { return false; }

    static const std::string& name()
    {
        static const std::string name = Dumux::getParamFromGroup<std::string>(std::to_string(id), "Component.Name", "gas");
        return name;
    }

    static Scalar molarMass()
    {
        static const Scalar molarMass = Dumux::getParamFromGroup<Scalar>(std::to_string(id), "Component.MolarMass", 0.02);
        return molarMass;
    }

    static Scalar gasDensity(Scalar temperature, Scalar pressure)
    {
        const auto& t = tables_();
        return t.rhoSurface*std::max(interpolate_(t.p, t.binv, pressure), Scalar(1e-6));
    }

    static Scalar gasMolarDensity(Scalar temperature, Scalar pressure)
    { return gasDensity(temperature, pressure)/molarMass(); }

    static Scalar gasViscosity(Scalar temperature, Scalar pressure)
    {
        const auto& t = tables_();
        return std::max(interpolate_(t.p, t.mu, pressure), Scalar(1e-8));
    }

    //! inverse of gasDensity (bisection; the density rises with pressure)
    static Scalar gasPressure(Scalar temperature, Scalar density)
    {
        Scalar lo = 1e3, hi = 1e9;
        for (int i = 0; i < 100; ++i) {
            const Scalar mid = 0.5*(lo + hi);
            (gasDensity(temperature, mid) < density ? lo : hi) = mid;
        }
        return 0.5*(lo + hi);
    }
};

} // end namespace RunsimDumux

#endif
