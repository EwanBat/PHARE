// Helpers of the outflow updater tests (test_updater_outflow_faces.cpp, _layout.cpp)
#ifndef PHARE_TESTS_CORE_NUMERICS_ION_UPDATER_OUTFLOW_UPDATER_HELPERS_HPP
#define PHARE_TESTS_CORE_NUMERICS_ION_UPDATER_OUTFLOW_UPDATER_HELPERS_HPP

#include "inflow_updater_fixture.hpp"

#include "core/numerics/boundary_condition/particle_boundary_condition_outflow.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>

namespace PHARE::core::inflow_test
{
template<std::size_t interp>
using Outflow_t = ParticleBoundaryConditionOutflow<typename Setup2D<interp>::ParticleArray,
                                                   typename Setup2D<interp>::Field_t,
                                                   typename Setup2D<interp>::GridLayout>;

/**
 * Load a drifting Maxwellian (density n, velocity V, thermal velocity vth, ppc per cell) in the
 * cells of @p cells, each particle in the patch that holds its cell. Each cell has its own random
 * sequence: the particles do not depend on how the domain is cut into patches. With @p label, each
 * particle gets its own weight, n / ppc (1 + 1e-9 id): the pusher keeps the weight, so it names the
 * particle.
 */
template<std::size_t interp, typename Box_t>
std::size_t load(World<interp>& world, Box_t const& cells, double const n,
                 std::array<double, 3> const& V, double const vth, std::uint32_t const ppc,
                 bool const label = false, std::uint32_t const seed = 7)
{
    using Particle_t = typename Setup2D<interp>::Particle_t;
    std::size_t id   = 0;
    for (int i = cells.lower[0]; i <= cells.upper[0]; ++i)
        for (int j = cells.lower[1]; j <= cells.upper[1]; ++j)
        {
            std::seed_seq seq{seed, static_cast<std::uint32_t>(i + 1000),
                              static_cast<std::uint32_t>(j + 1000)};
            std::mt19937_64 gen{seq};
            std::uniform_real_distribution<double> uniform{0., 1.};
            std::normal_distribution<double> normal{0., 1.};

            std::array<int, 2> const cell{i, j};
            auto* owner = &world.patches[0]->pops[0]->domain;
            for (auto& patch : world.patches)
                if (isIn(cell, patch->box))
                    owner = &patch->pops[0]->domain;

            for (std::uint32_t k = 0; k < ppc; ++k)
            {
                std::array<double, 3> v{};
                for (std::size_t c = 0; c < 3; ++c)
                    v[c] = V[c] + vth * normal(gen);
                std::array<double, 2> const delta{uniform(gen), uniform(gen)};
                double const w = n / ppc * (label ? 1. + 1e-9 * static_cast<double>(id) : 1.);
                owner->push_back(Particle_t{w, cell, delta, v});
                ++id;
            }
        }
    return id;
}

/** centred B-spline shape of interpolation order @p order, @p s in cells */
inline double bspline(std::size_t const order, double const s)
{
    double const a = std::abs(s);
    if (order == 1)
        return a < 1. ? 1. - a : 0.;
    if (order == 2)
        return a <= 0.5 ? 0.75 - a * a : (a < 1.5 ? 0.5 * (1.5 - a) * (1.5 - a) : 0.);
    return a <= 1. ? 2. / 3. - a * a + 0.5 * a * a * a
                   : (a < 2. ? (2. - a) * (2. - a) * (2. - a) / 6. : 0.);
}

/** what a node k cells from the face (k + 1/2 for a dual node) reads for a profile f(d) (d in
 * cells from the face, f = 0 beyond the face), divided by the part of its shape inside the domain:
 * what the outflow face gives after completing the node */
template<typename Fn>
inline double completedNode(std::size_t const order, double const k, double const insideFraction, Fn&& f)
{
    int constexpr nq = 40000;
    double const lo  = std::max(0., k - 2.);
    double const hi  = k + 2.;
    double const h   = (hi - lo) / nq;
    double sum       = 0.;
    for (int q = 0; q < nq; ++q)
    {
        double const d = lo + (q + 0.5) * h;
        sum += bspline(order, d - k) * f(d) * h;
    }
    return sum / insideFraction;
}

} // namespace PHARE::core::inflow_test

#endif
