#ifndef PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_DAUGHTON_FACE_SUMS_HPP
#define PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_DAUGHTON_FACE_SUMS_HPP

#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/numerics/boundary_condition/daughton_injection.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

/**
 * @file
 * The 10 sums of the Daughton fit (daughton::Sums) as node fields, so PHARE's border sums can
 * complete them at the nodes that patches share (D8, step 6 of the plan).
 *
 *     field k:   0       1  2  3          4   5   6   7   8   9
 *                S0      S1x S1y S1z      S2xx xy  xz  yy  yz  zz
 *
 * Deposit: each particle adds w (1, v, v v) times the order-1 hat to the 2^dim primal nodes
 * around it (the order-1 shape, whatever PHARE's interpolation order: the fit reads nodes 1 and 2,
 * whose order-1 support is inside the domain). Primal node k (AMR) sits on the lower edge of cell k.
 */
namespace PHARE::core::daughton
{
inline constexpr std::size_t nbrSums = 10;

//! local index of primal node @p node (AMR index) in a field of @p layout
template<typename GridLayoutT>
std::array<std::uint32_t, GridLayoutT::dimension>
localNode(GridLayoutT const& layout, std::array<int, GridLayoutT::dimension> const& node)
{
    std::array<std::uint32_t, GridLayoutT::dimension> local;
    for (std::size_t d = 0; d < GridLayoutT::dimension; ++d)
        local[d] = static_cast<std::uint32_t>(
            node[d] - layout.AMRBox().lower[d]
            + static_cast<int>(layout.physicalStartIndex(QtyCentering::primal,
                                                         static_cast<Direction>(d))));
    return local;
}


//! the 10 sums at primal node @p node (AMR index), read from the fields
template<typename FieldT, typename GridLayoutT>
Sums readSums(std::array<FieldT*, nbrSums> const& fields, GridLayoutT const& layout,
              std::array<int, GridLayoutT::dimension> const& node)
{
    auto const at = localNode(layout, node);
    Sums s;
    s.s0 = (*fields[0])(at);
    for (std::size_t a = 0; a < 3; ++a)
        s.s1[a] = (*fields[1 + a])(at);
    for (std::size_t k = 0; k < 6; ++k)
        s.s2[k] = (*fields[4 + k])(at);
    return s;
}


/**
 * @brief Add the particles of @p particles whose cell passes @p keep to the 10 sum fields, with
 * the order-1 hat.
 */
template<typename Particles, typename FieldT, typename GridLayoutT, typename Keep>
void depositSums(Particles const& particles, std::array<FieldT*, nbrSums> const& fields,
                 GridLayoutT const& layout, Keep&& keep)
{
    constexpr std::size_t dim = GridLayoutT::dimension;
    for (auto const& p : particles)
    {
        if (!keep(p.iCell))
            continue;
        std::array<double, 10> q;
        q[0] = p.weight;
        for (std::size_t a = 0; a < 3; ++a)
            q[1 + a] = p.weight * p.v[a];
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = a; b < 3; ++b)
                q[4 + pairIndex(a, b)] = p.weight * p.v[a] * p.v[b];

        // the 2^dim nodes of the particle's cell: node iCell (weight 1 - delta) and iCell + 1
        for (std::size_t corner = 0; corner < (1u << dim); ++corner)
        {
            std::array<int, dim> node;
            double w = 1.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                bool const up = (corner >> d) & 1u;
                node[d]       = p.iCell[d] + (up ? 1 : 0);
                w *= up ? p.delta[d] : 1. - p.delta[d];
            }
            auto const at = localNode(layout, node);
            for (std::size_t k = 0; k < nbrSums; ++k)
                (*fields[k])(at) += w * q[k];
        }
    }
}

} // namespace PHARE::core::daughton

#endif // PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_DAUGHTON_FACE_SUMS_HPP
