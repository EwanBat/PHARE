#ifndef PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_FACE_STRAYS_HPP
#define PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_FACE_STRAYS_HPP

#include "core/utilities/box/box.hpp"
#include "core/utilities/range/range.hpp"
#include "core/def.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace PHARE::core
{
/**
 * @brief The stray boxes of one patch for the ion updater (root level only), per population: only
 * where that population's particle condition hands its strays over (handsStraysOver: Daughton,
 * open). Empty on the other levels and for a patch that touches no such face.
 *
 * A stray is a stock particle that a push carries into a neighbour patch's cells. Where the
 * condition holds the only copy of it (a Daughton draw belongs to the patch that owns the face
 * cell), this patch must deposit it in both pushes, then hand it over at Leavers. Where the
 * neighbour holds a twin (the inflow's keyed draws), nothing is listed: the twin is deposited.
 *
 *     2D, two patches A, B along the x-lower face:
 *
 *        ghost │ ▓ B      ▓: A's stray box (B's cells in front of A's ghost box overhang)
 *        ──────┼──────
 *        ghost │   A
 *             face
 *
 * Ported from the open-BC work of 2026-11-29 (OpenFaces, its "keep" part left out), see the vault
 * note "Open BC - strays at patch borders".
 */
template<std::size_t dim>
class FaceStrays
{
public:
    using Box_t = Box<int, dim>;

    struct Boxes
    {
        std::string population;
        std::vector<Box_t> strays; //!< neighbour's cells in front of this patch's ghost boxes
    };

    FaceStrays() = default;
    explicit FaceStrays(std::vector<Boxes> boxes)
        : boxes_{std::move(boxes)}
    {
    }

    NO_DISCARD bool empty() const { return boxes_.empty(); }

    //! the boxes of @p name, or null if it hands no stray over on this patch
    NO_DISCARD Boxes const* of(std::string const& name) const
    {
        auto const it = std::find_if(boxes_.begin(), boxes_.end(),
                                     [&](auto const& b) { return b.population == name; });
        return it == boxes_.end() ? nullptr : &*it;
    }

    /** @brief Move the strays of @p pop to the front of @p stock and return their range, to be
     * deposited. Empty (and @p stock untouched) where the population has no stray box. */
    template<typename Population, typename ParticleArray>
    NO_DISCARD auto strays(Population const& pop, ParticleArray& stock) const
    {
        auto const* boxes = of(pop.name());
        if (!boxes or boxes->strays.empty() or stock.size() == 0)
            return makeRange(stock, 0, 0);
        return stock.partition(makeIndexRange(stock), [&](auto const& cell) {
            return isIn(Point{cell}, boxes->strays);
        });
    }

private:
    std::vector<Boxes> boxes_;
};

} // namespace PHARE::core

#endif // PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_FACE_STRAYS_HPP
