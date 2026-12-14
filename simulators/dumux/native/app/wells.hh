// SPDX-License-Identifier: GPL-3.0-or-later
/*!
 * \file
 * \brief Wells for the reservoir application: Peaceman-style connections, rate and BHP control, up to three phases.
 *
 * Everything is SI. A connection carries wi so that the volumetric flow into (or out of) the cell is
 *     q [m3/s] = wi * mobility [1/(Pa s)] * (p_bhp - p_cell)       (injector, total mobility)
 *     q [m3/s] = wi * mobility_phase * (p_cell - p_bhp)            (producer, per phase)
 * The bottom-hole pressure is solved from the control target with the mobilities and pressures of the
 * current Newton iterate (see WellNewtonSolver), so at convergence it is consistent with the end of the time
 * step. The sources themselves are implicit in the cell's own state.
 *
 * Phase order everywhere: water 0, oil 1, gas 2. A two-phase run keeps gas at zero mobility.
 */
#ifndef RUNSIM_DUMUX_WELLS_HH
#define RUNSIM_DUMUX_WELLS_HH

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace RunsimDumux {

constexpr int W = 0, O = 1, G = 2, NPH = 3;
using PhaseArray = std::array<double, NPH>;

struct Connection
{
    int element;        //!< element (CpGrid leaf index) of the connected cell
    double wi;          //!< well index [m3]
    double depth;       //!< depth of the cell centre [m]
};

/*! Control of a well from some time on. Targets are SI: surface m3/s for rates, Pa for pressures. */
struct Control
{
    bool open = true;
    std::string mode;   //!< injector: RATE | BHP;  producer: ORAT | LRAT | GRAT | BHP
    double target = 0.0;    //!< rate (RATE, ORAT, LRAT, GRAT) or pressure (BHP)
    double bhpLimit = 0.0;  //!< injector: maximum BHP; producer: minimum BHP [Pa]
    int injPhase = W;       //!< what an injector injects: water or gas
};

struct Event
{
    double time;        //!< [s]
    std::string well;
    Control control;
};

struct Well
{
    std::string name;
    bool injector = false;
    std::vector<Connection> connections;
    Control control;
    double refDepth = 0.0;      //!< depth the BHP refers to [m]: the first connection, as in Eclipse
    double rhoWellbore = 0.0;   //!< density of the fluid in the wellbore [kg/m3], from the previous step
    double bhp = 1e5;           //!< operating bottom-hole pressure [Pa]
    //! A rate-controlled well that has not reached its pressure limit imposes its target as fixed mass rates
    //! per connection (shares of the target by connection mobility, taken from the current Newton iterate).
    //! That keeps the Jacobian consistent: such a source does not depend on its own cell's unknowns.
    bool rateForm = false;
    std::vector<PhaseArray> fixed;      //!< kg/s per connection and phase, positive magnitudes
    // rates of the last accepted step, surface m3/s (injector: the injected phase; producer: produced)
    PhaseArray q{};
    PhaseArray cum{};           //!< surface m3
    PhaseArray markCum{};       //!< totals at the last report
};

/*! State of one connected cell as the BHP solver and the rate report need it. */
struct CellState
{
    double pOil;        //!< oil-phase pressure [Pa] minus the wellbore head to the reference depth: the pressure
                        //!< the well equation compares with the BHP
    PhaseArray lam;     //!< phase mobilities kr/mu [1/(Pa s)]
    PhaseArray rho;     //!< in-situ densities [kg/m3]
};

/*! Surface densities [kg/m3]. */
struct Surface
{
    PhaseArray rho;
};

//! surface volume flow per Pa of drawdown of one phase through connection k [sm3/s/Pa]
inline double conductance(const Well& w, std::size_t k, const CellState& st, const Surface& s, int ph)
{
    return w.connections[k].wi*st.lam[ph]*st.rho[ph]/s.rho[ph];
}

//! which phases a producer's rate target counts
inline PhaseArray targetWeights(const std::string& mode)
{
    if (mode == "ORAT") return {0.0, 1.0, 0.0};
    if (mode == "GRAT") return {0.0, 0.0, 1.0};
    return {1.0, 1.0, 0.0};                                 // LRAT
}

//! surface conductance a rate control works against, for connection k
inline double controlConductance(const Well& w, std::size_t k, const CellState& st, const Surface& s)
{
    if (w.injector) {
        const double lamT = st.lam[W] + st.lam[O] + st.lam[G];
        return w.connections[k].wi*lamT*st.rho[w.control.injPhase]/s.rho[w.control.injPhase];
    }
    const auto weight = targetWeights(w.control.mode);
    double a = 0.0;
    for (int ph = 0; ph < NPH; ++ph)
        if (weight[ph] > 0.0)
            a += weight[ph]*conductance(w, k, st, s, ph);
    return a;
}

struct BhpSolution
{
    double bhp;
    bool limited;       //!< a rate control that could not be met within the pressure limit
};

/*!
 * Operating BHP of a well from its control and the states of its connected cells.
 * Rate controls solve the linear well equation for the BHP and then respect the pressure limit.
 */
inline BhpSolution solveBhp(const Well& w, const std::vector<CellState>& cells, const Surface& s)
{
    const auto& c = w.control;
    if (c.mode == "BHP")
        return {c.target, false};

    double sumA = 0.0, sumAP = 0.0;
    for (std::size_t k = 0; k < w.connections.size(); ++k) {
        const double a = controlConductance(w, k, cells[k], s);
        sumA += a;
        sumAP += a*cells[k].pOil;
    }
    if (sumA <= 0.0)
        return {c.bhpLimit, true};

    if (w.injector) {
        const double bhp = (c.target + sumAP)/sumA;
        return {std::min(bhp, c.bhpLimit), bhp > c.bhpLimit};
    }
    const double bhp = (sumAP - c.target)/sumA;
    return {std::max(bhp, c.bhpLimit), bhp < c.bhpLimit};
}

/*!
 * Mass rates [kg/s] per connection and phase that deliver the rate target, shared out by connection mobility:
 * every phase flows through a connection in proportion to its own conductance.
 */
inline std::vector<PhaseArray> rateShares(const Well& w, const std::vector<CellState>& cells, const Surface& s)
{
    const auto& c = w.control;
    std::vector<PhaseArray> out(w.connections.size(), PhaseArray{});
    double sumA = 0.0;
    for (std::size_t k = 0; k < w.connections.size(); ++k)
        sumA += controlConductance(w, k, cells[k], s);
    if (sumA <= 0.0)
        return out;
    for (std::size_t k = 0; k < w.connections.size(); ++k) {
        if (w.injector) {
            const double share = c.target*controlConductance(w, k, cells[k], s)/sumA;     // surface m3/s into this connection
            out[k][c.injPhase] = share*s.rho[c.injPhase];
        }
        else
            for (int ph = 0; ph < NPH; ++ph)
                out[k][ph] = c.target*conductance(w, k, cells[k], s, ph)/sumA*s.rho[ph];
    }
    return out;
}

/*! Surface rates [m3/s] at the given state: an injector's injected phase; a producer's three phases. */
inline PhaseArray surfaceRates(const Well& w, const std::vector<CellState>& cells, const Surface& s)
{
    PhaseArray q{};
    if (w.rateForm) {
        for (std::size_t k = 0; k < w.connections.size(); ++k)
            for (int ph = 0; ph < NPH; ++ph)
                q[ph] += w.fixed[k][ph]/s.rho[ph];
        return q;
    }
    for (std::size_t k = 0; k < w.connections.size(); ++k) {
        const auto& st = cells[k];
        if (w.injector) {
            const int ph = w.control.injPhase;
            q[ph] += std::max(controlConductance(w, k, st, s)*(w.bhp - st.pOil), 0.0);
        }
        else
            for (int ph = 0; ph < NPH; ++ph)
                q[ph] += conductance(w, k, st, s, ph)*std::max(st.pOil - w.bhp, 0.0);
    }
    return q;
}

/*!
 * Density of the fluid in the wellbore [kg/m3] from the connections' states at the current BHP: an injector holds
 * what it injects; a producer holds the produced mixture (in-situ phase flows weighted by their densities).
 */
inline double wellboreDensity(const Well& w, const std::vector<CellState>& rawCells)
{
    double sumQ = 0.0, sumQRho = 0.0;
    for (std::size_t k = 0; k < w.connections.size(); ++k) {
        const auto& st = rawCells[k];
        if (w.injector)
            return st.rho[w.control.injPhase];
        const double dp = std::max(st.pOil - w.bhp, 0.0);
        for (int ph = 0; ph < NPH; ++ph) {
            const double q = w.connections[k].wi*st.lam[ph]*dp;
            sumQ += q;
            sumQRho += q*st.rho[ph];
        }
    }
    return sumQ > 0.0 ? sumQRho/sumQ : rawCells.empty() ? 0.0 : rawCells[0].rho[O];
}

} // end namespace RunsimDumux

#endif
