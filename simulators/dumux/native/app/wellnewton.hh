// SPDX-License-Identifier: GPL-3.0-or-later
/*!
 * \file
 * \brief A Newton solver that re-solves the wells' bottom-hole pressures before every iteration, so that a
 *        rate-controlled well delivers its target rate at the end of the time step (not at its start).
 */
#ifndef RUNSIM_DUMUX_WELLNEWTON_HH
#define RUNSIM_DUMUX_WELLNEWTON_HH

#include <functional>
#include <utility>

#include <dumux/nonlinear/newtonsolver.hh>

namespace RunsimDumux {

template<class Assembler, class LinearSolver>
class WellNewtonSolver : public Dumux::NewtonSolver<Assembler, LinearSolver>
{
    using ParentType = Dumux::NewtonSolver<Assembler, LinearSolver>;
    using Variables = typename ParentType::Variables;

public:
    using ParentType::ParentType;

    //! called with the current iterate before every Newton iteration
    void onIteration(std::function<void(const Variables&)> callback)
    { callback_ = std::move(callback); }

private:
    void newtonBeginStep(const Variables& vars) override
    {
        ParentType::newtonBeginStep(vars);
        if (callback_)
            callback_(vars);
    }

    std::function<void(const Variables&)> callback_;
};

} // end namespace RunsimDumux

#endif
