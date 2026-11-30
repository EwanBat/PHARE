#ifndef PHARE_AMR_UTILITIES_BOUNDARY_FACE_STRAYS_HPP
#define PHARE_AMR_UTILITIES_BOUNDARY_FACE_STRAYS_HPP

#include "amr/utilities/box/amr_box.hpp"
#include "amr/utilities/boundary/physical_boundary_boxes.hpp"

#include "core/numerics/boundary_condition/face_strays.hpp"
#include "core/numerics/boundary_condition/particle_boundary_condition.hpp"

#include "SAMRAI/hier/IntVector.h"
#include "SAMRAI/hier/Patch.h"

#include <algorithm>
#include <vector>

namespace PHARE::amr
{
/**
 * @brief The stray boxes of @p patch (core::FaceStrays): for each population, core::strayBoxes of
 * each physical boundary box (face, corner, 3D edge) whose particle condition for that population
 * hands its strays over. Root level only, where the particle conditions act. A population with no
 * such face is left out (a wind population at a hybrid-inflow face: its strays have a twin).
 */
template<typename GridLayoutT, typename BoundaryManagerT, typename Ions>
NO_DISCARD core::FaceStrays<GridLayoutT::dimension>
makeFaceStraysFor(SAMRAI::hier::Patch const& patch, BoundaryManagerT const& boundaryManager,
                  Ions const& ions)
{
    constexpr auto dim = GridLayoutT::dimension;
    using Boxes        = typename core::FaceStrays<dim>::Boxes;
    if (patch.getPatchLevelNumber() != 0)
        return {};

    std::vector<Boxes> populations;
    for (auto const& pop : ions)
        populations.push_back(Boxes{pop.name(), {}});

    SAMRAI::hier::IntVector const ghostWidth{
        patch.getDim(), static_cast<int>(GridLayoutT::options.particle_ghost_width)};
    auto const domainBox = phare_box_from<dim>(patch.getBox());

    forEachPhysicalBoundaryBox<dim>(patch, ghostWidth, boundaryManager, [&](auto const& bBox) {
        auto const strays = core::strayBoxes(bBox.box, domainBox);
        for (auto& pop : populations)
        {
            auto const condition = bBox.boundary.getParticleCondition(pop.population);
            if (condition and condition->handsStraysOver())
                pop.strays.insert(pop.strays.end(), strays.begin(), strays.end());
        }
    });

    std::erase_if(populations, [](auto const& pop) { return pop.strays.empty(); });
    return core::FaceStrays<dim>{std::move(populations)};
}

} // namespace PHARE::amr

#endif // PHARE_AMR_UTILITIES_BOUNDARY_FACE_STRAYS_HPP
