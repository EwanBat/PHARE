#ifndef PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_OHM_MOMENT_GHOSTS_HPP
#define PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_OHM_MOMENT_GHOSTS_HPP

#include "core/boundary/boundary_defs.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/utilities/box/box.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace PHARE::core
{
namespace detail
{
    // call fn(index) for every index of `field` whose component along `dir` is `at`
    template<std::size_t dimension, typename Field, typename Fn>
    void forEachInPlane(Field const& field, std::size_t const dir, std::uint32_t const at, Fn&& fn)
    {
        auto const shape = field.shape();

        std::size_t count = 1;
        for (std::size_t d = 0; d < dimension; ++d)
            if (d != dir)
                count *= shape[d];

        for (std::size_t c = 0; c < count; ++c)
        {
            std::array<std::uint32_t, dimension> ix{};
            std::size_t rest = c;
            for (std::size_t d = 0; d < dimension; ++d)
            {
                if (d == dir)
                    continue;
                ix[d] = static_cast<std::uint32_t>(rest % shape[d]);
                rest /= shape[d];
            }
            ix[dir] = at;
            fn(ix);
        }
    }

    // copy every value of `field` whose index along `dir` is `from` to index `to`
    template<std::size_t dimension, typename Field>
    void copyPlane(Field& field, std::size_t const dir, std::uint32_t const to,
                   std::uint32_t const from)
    {
        forEachInPlane<dimension>(field, dir, to, [&](auto ix) {
            auto const target = ix;
            ix[dir]           = from;
            field(target)     = field(ix);
        });
    }

    // mirror one field across the face of `location`, with the centering of its quantity
    template<typename GridLayout, typename Field>
    void mirrorAcrossFace(Field& field, BoundaryLocation const location, GridLayout const& layout)
    {
        auto const direction = getDirection(location);
        auto const dir       = static_cast<std::size_t>(direction);
        bool const lower     = getSide(location) == Side::Lower;
        bool const primal
            = GridLayout::centering(field.physicalQuantity())[dir] == QtyCentering::primal;

        // first physical node from the face: on it (primal) or half a cell inside (dual)
        auto const first    = static_cast<int>(lower ? layout.physicalStartIndex(field, direction)
                                                     : layout.physicalEndIndex(field, direction));
        auto const ghostEnd = static_cast<int>(lower ? layout.ghostStartIndex(field, direction)
                                                     : layout.ghostEndIndex(field, direction));
        int const nGhosts   = lower ? first - ghostEnd : ghostEnd - first;
        int const outward   = lower ? -1 : 1;
        int const shift     = primal ? 0 : 1; // a dual ghost k mirrors inside node k - 1

        for (int k = 1; k <= nGhosts; ++k)
            copyPlane<GridLayout::dimension>(
                field, dir, static_cast<std::uint32_t>(first + outward * k),
                static_cast<std::uint32_t>(first - outward * (k - shift)));
    }
} // namespace detail


//! true if @p ghostBox is beyond @p domain in one direction only (a face box, not an edge or a
//! corner box)
template<std::size_t dimension>
bool isFaceBox(Box<int, dimension> const& ghostBox, Box<int, dimension> const& domain)
{
    std::size_t beyond = 0;
    for (std::size_t d = 0; d < dimension; ++d)
        if (ghostBox.upper[d] < domain.lower[d] or ghostBox.lower[d] > domain.upper[d])
            ++beyond;
    return beyond == 1;
}


/**
 * @brief Mirror the total charge density and charge flux across a physical face, into the
 * ghost nodes Ohm's law reads one node beyond the patch (#1577). The messenger gives the flux on
 * the moment nodes and averages it to the E nodes after: the average of a mirrored flux is the
 * mirror of the average.
 *
 * Node face - k takes node face + k (primal); node face - 1/2 - k takes face + 1/2 + k (dual
 * along the normal). All flux components are mirrored even. This is what the field Neumann
 * condition does to E and B (E(-1) = E(1)), and it is exact for a uniform plasma.
 *
 *             ghost │ inside
 *   n    :  n2  n1  n0  n1  n2        (n0 on the face)
 *   G_n  :    g1  g0│g0  g1           (dual: no node on the face)
 *
 * The whole row along the face is mirrored, ghost nodes at the patch ends included, so a corner
 * between two such faces gets the double mirror whatever face comes first. Only a face box acts
 * (beyond the patch in one direction): corner and edge boxes do nothing, so each face mirrors
 * once. What every face does by default (IParticleBoundaryCondition::fillOhmMomentGhosts).
 */
template<typename GridLayout, typename Field, typename VecField, std::size_t dimension>
void mirrorOhmMomentsAcrossFace(Field& chargeDensity, VecField& chargeFlux,
                                BoundaryLocation const location,
                                Box<int, dimension> const& ghostBox, GridLayout const& layout)
{
    if (!isFaceBox(ghostBox, layout.AMRBox()))
        return;

    detail::mirrorAcrossFace(chargeDensity, location, layout);
    for (std::size_t c = 0; c < 3; ++c)
        detail::mirrorAcrossFace(chargeFlux[c], location, layout);
}

} // namespace PHARE::core

#endif // PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_OHM_MOMENT_GHOSTS_HPP
