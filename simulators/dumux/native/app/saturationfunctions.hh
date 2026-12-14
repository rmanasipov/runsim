// SPDX-License-Identifier: GPL-3.0-or-later
/*!
 * \file
 * \brief Tabulated two-phase saturation functions with the linear interpolation an Eclipse simulator uses
 *        (SWOF: Sw, krw, krow, pcow). Outside the table the end values are held.
 */
#ifndef RUNSIM_DUMUX_SATURATIONFUNCTIONS_HH
#define RUNSIM_DUMUX_SATURATIONFUNCTIONS_HH

#include <algorithm>
#include <stdexcept>
#include <vector>

#include <dumux/material/fluidmatrixinteractions/fluidmatrixinteraction.hh>
#include <dumux/material/fluidmatrixinteractions/2p/materiallaw.hh>

namespace RunsimDumux {

class PiecewiseLinear
{
public:
    PiecewiseLinear() = default;
    PiecewiseLinear(std::vector<double> x, std::vector<double> y) : x_(std::move(x)), y_(std::move(y))
    {
        if (x_.size() < 2 || x_.size() != y_.size())
            throw std::invalid_argument("a saturation table needs at least two rows with matching columns");
        for (std::size_t i = 1; i < x_.size(); ++i)
            if (!(x_[i] > x_[i - 1]))
                throw std::invalid_argument("saturations in a table must increase");
    }

    double eval(double x) const
    {
        if (x <= x_.front()) return y_.front();
        if (x >= x_.back()) return y_.back();
        const auto i = segment_(x);
        return y_[i] + slope_(i)*(x - x_[i]);
    }

    double derivative(double x) const
    {
        if (x < x_.front() || x > x_.back()) return 0.0;
        return slope_(segment_(x));
    }

private:
    std::size_t segment_(double x) const
    {
        const auto it = std::upper_bound(x_.begin(), x_.end(), x);
        return std::min<std::size_t>(it - x_.begin() - 1, x_.size() - 2);
    }
    double slope_(std::size_t i) const { return (y_[i + 1] - y_[i])/(x_[i + 1] - x_[i]); }

    std::vector<double> x_, y_;
};

template<class S>
class TabulatedTwoPMaterialLaw
: public Dumux::FluidMatrix::Adapter<TabulatedTwoPMaterialLaw<S>, Dumux::FluidMatrix::PcKrSw>
{
public:
    using Scalar = S;

    static constexpr int numFluidPhases() { return 2; }
    static constexpr bool isRegularized() { return false; }

    TabulatedTwoPMaterialLaw(const std::vector<Scalar>& sw, const std::vector<Scalar>& pc,
                             const std::vector<Scalar>& krw, const std::vector<Scalar>& krn)
    : pc_(sw, pc), krw_(sw, krw), krn_(sw, krn), sw_(sw), pcData_(pc)
    {}

    Scalar pc(const Scalar sw) const { return pc_.eval(sw); }
    Scalar dpc_dsw(const Scalar sw) const { return pc_.derivative(sw); }
    //! inverse of a (monotonically decreasing) table; constant pc has no inverse and gives the first saturation
    Scalar sw(const Scalar pc) const
    {
        const auto n = sw_.size();
        for (std::size_t i = 0; i + 1 < n; ++i) {
            const Scalar a = pcData_[i], b = pcData_[i + 1];
            if ((a - pc)*(b - pc) <= 0.0 && a != b)
                return sw_[i] + (pc - a)/(b - a)*(sw_[i + 1] - sw_[i]);
        }
        return pc >= pcData_.front() ? sw_.front() : sw_.back();
    }
    Scalar dsw_dpc(const Scalar pc) const
    {
        const Scalar d = pc_.derivative(sw(pc));
        return d != 0.0 ? 1.0/d : 0.0;
    }
    Scalar krw(const Scalar sw) const { return krw_.eval(sw); }
    Scalar dkrw_dsw(const Scalar sw) const { return krw_.derivative(sw); }
    Scalar krn(const Scalar sw) const { return krn_.eval(sw); }
    Scalar dkrn_dsw(const Scalar sw) const { return krn_.derivative(sw); }

private:
    PiecewiseLinear pc_, krw_, krn_;
    std::vector<Scalar> sw_, pcData_;
};

/*!
 * Three-phase saturation functions with Stone's second model for the oil, from the tables an Eclipse deck gives
 * (SWOF: Sw, krw, krow, pcow;  SGOF: Sg, krg, krog, pcog). Capillary pressures are pcow = po - pw and pcog = pg - po;
 * pcAlpha = 1 makes DuMux's three-phase pressures pn = pg - pcgn and pw = pn - pcnw.
 */
template<class S>
class TabulatedThreePMaterialLaw
: public Dumux::FluidMatrix::Adapter<TabulatedThreePMaterialLaw<S>, Dumux::FluidMatrix::ThreePhasePcKrSw>
{
public:
    using Scalar = S;

    static constexpr int numFluidPhases() { return 3; }
    static constexpr bool isRegularized() { return false; }

    TabulatedThreePMaterialLaw(const std::vector<Scalar>& sw, const std::vector<Scalar>& krw,
                               const std::vector<Scalar>& krow, const std::vector<Scalar>& pcow,
                               const std::vector<Scalar>& sg, const std::vector<Scalar>& krg,
                               const std::vector<Scalar>& krog, const std::vector<Scalar>& pcog)
    : krw_(sw, krw), krow_(sw, krow), pcow_(sw, pcow), krg_(sg, krg), krog_(sg, krog), pcog_(sg, pcog)
    , krocw_(krow.front())
    {}

    Scalar pcnw(const Scalar sw, const Scalar) const { return pcow_.eval(sw); }
    Scalar pcgn(const Scalar sw, const Scalar sn) const { return pcog_.eval(1.0 - sw - sn); }
    Scalar pcgw(const Scalar sw, const Scalar sn) const { return pcnw(sw, sn) + pcgn(sw, sn); }
    Scalar pcAlpha(const Scalar, const Scalar) const { return 1.0; }

    Scalar krw(const Scalar sw, const Scalar) const { return krw_.eval(sw); }
    Scalar krg(const Scalar sw, const Scalar sn) const { return krg_.eval(1.0 - sw - sn); }
    Scalar krn(const Scalar sw, const Scalar sn) const
    {
        const Scalar sg = 1.0 - sw - sn;
        const Scalar w = krw_.eval(sw), g = krg_.eval(sg);
        const Scalar o = krocw_*((krow_.eval(sw)/krocw_ + w)*(krog_.eval(sg)/krocw_ + g) - (w + g));
        return std::max(o, Scalar(0));
    }
    Scalar kr(const int phaseIdx, const Scalar sw, const Scalar sn) const
    {
        if (phaseIdx == 0) return krw(sw, sn);
        if (phaseIdx == 1) return krn(sw, sn);
        return krg(sw, sn);
    }

private:
    PiecewiseLinear krw_, krow_, pcow_, krg_, krog_, pcog_;
    Scalar krocw_;                      //!< oil relative permeability at connate water, no gas
};

} // end namespace RunsimDumux

#endif
