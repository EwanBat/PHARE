#ifndef PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_PARTICLE_BOUNDARY_CONDITION_OUTFLOW_HPP
#define PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_PARTICLE_BOUNDARY_CONDITION_OUTFLOW_HPP

#include "core/boundary/boundary_defs.hpp"
#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/numerics/boundary_condition/ohm_moment_ghosts.hpp"
#include "core/numerics/boundary_condition/particle_boundary_condition.hpp"

#include <cstddef>
#include <cstdint>

namespace PHARE::core
{
/**
 * @brief Particle boundary condition for an outflow boundary (hybrid side of the "open" type):
 * particles leave, nothing comes back.
 *
 * Leavers. The condition does not touch the particles. The ion updater already does the work at
 * the real push: a domain particle that crosses the face lands in a ghost cell beyond it, which
 * is not in the non-level-ghost box (nothing beyond a physical face is), so it is erased with the
 * other particles that left the domain, and it is not deposited. Nothing is kept beyond the face.
 *
 *              ghost │ domain
 *        erased  x <─┼── o     real push: the updater drops it (IonUpdater::updateAndDepositAll_)
 *
 * Face nodes. Nothing is deposited beyond the face, so a node whose shape crosses the face gets
 * only the part of its shape that is inside. After each deposit (PredictedMoments, Moments),
 * before the border sums, the density and the flux of such a node are divided by that part.
 * This is exact for a uniform plasma near the face. For the B-spline shapes, node k from the
 * face. The density is on primal nodes (k = 0 on the face). The flux is on the E nodes (fluxE,
 * the flux Ohm's law reads): a component dual along the face normal (F_x at an x face) has its
 * first node half a cell inside (k = 0 at face + 1/2):
 *
 *                 primal (n, F_t)             dual along the normal (F_n)
 *       order     k=0      k=1       k=2      k=0        k=1
 *         1       1/2      1         1        7/8        1
 *         2       1/2      47/48     1        5/6        1
 *         3       1/2      23/24     1        307/384    383/384
 *
 * Only the particle moments of the population (density, flux) are touched: B, E and the other
 * fields at the face are the field conditions' job. Along the face the whole node row is scaled,
 * ghost nodes at the patch ends included: at orders 2 and 3 a patch deposits there on nodes a
 * neighbour owns, and the border sums add that part to the neighbour's.
 * The scaling is linear, so each patch scales its own part and the border sums still add up.
 * Where two outflow faces meet, each face scales its own nodes: a corner node is scaled by both,
 * which is right because the shape is a product of 1D shapes. Boxes of a corner or an edge
 * (codimension > 1) are skipped, so each face scales once.
 *
 * Not done here: the momentum tensor (deposited elsewhere, for diagnostics) and the refined levels
 * (the conditions act on the root level only). The damping layer near the face is on the field
 * side: DampingLayer in core/numerics/ohm/ohm.hpp.
 */
template<typename ParticleArrayT, typename FieldT, typename GridLayoutT>
class ParticleBoundaryConditionOutflow
    : public IParticleBoundaryCondition<ParticleArrayT, FieldT, GridLayoutT>
{
public:
    using Super     = IParticleBoundaryCondition<ParticleArrayT, FieldT, GridLayoutT>;
    using data_type         = Super::data_type;
    using vector_field_type = Super::vector_field_type;

    static constexpr std::size_t dimension    = Super::dimension;
    static constexpr std::size_t interp_order = GridLayoutT::options.interp_order;

    /** @brief Part of the shape of node k that is inside the domain, for a uniform plasma (the
     *  table above). 1 for the nodes the face does not cut. */
    static constexpr double insideFraction(std::size_t const k,
                                           QtyCentering const centering = QtyCentering::primal)
    {
        // [order - 1][k], k = 0, 1
        constexpr double primal[3][2] = {{1. / 2, 1.}, {1. / 2, 47. / 48}, {1. / 2, 23. / 24}};
        constexpr double dual[3][2]   = {{7. / 8, 1.}, {5. / 6, 1.}, {307. / 384, 383. / 384}};
        if (k > 1)
            return 1.;
        return (centering == QtyCentering::dual ? dual : primal)[interp_order - 1][k];
    }

    /** @brief Outflow acts after each deposit: PredictedMoments and Moments. */
    bool actsAt(ParticleBoundaryStage const stage) const override
    {
        return stage == ParticleBoundaryStage::PredictedMoments
               or stage == ParticleBoundaryStage::Moments;
    }

    ParticleBoundaryConditionType getType() const override
    {
        return ParticleBoundaryConditionType::Outflow;
    }

    void apply(ParticleBoundaryStage const stage, data_type& data,
               BoundaryLocation const location, Box<int, dimension> const& ghostBox,
               GridLayoutT const& gridLayout, double const /*time*/,
               double const /*dt*/) override
    {
        if (!actsAt(stage) or !isFaceBox(ghostBox, gridLayout.AMRBox()))
            return;

        completeFaceNodes_(data.density, location, gridLayout);
        for (std::size_t c = 0; c < 3; ++c)
            completeFaceNodes_(data.flux[c], location, gridLayout);
    }

    /** @brief Mirror the charge density and the charge flux (E nodes) across the face, into the
     *  ghost nodes Ohm's law reads (mirrorOhmMomentsAcrossFace, shared with the inflow face). */
    void fillOhmMomentGhosts(FieldT& chargeDensity, vector_field_type& chargeFluxE,
                             BoundaryLocation const location, Box<int, dimension> const& ghostBox,
                             GridLayoutT const& gridLayout) const override
    {
        mirrorOhmMomentsAcrossFace(chargeDensity, chargeFluxE, location, ghostBox, gridLayout);
    }

private:
    template<typename Field>
    static void completeFaceNodes_(Field& field, BoundaryLocation const location,
                                   GridLayoutT const& layout)
    {
        auto const direction = getDirection(location);
        auto const dir       = static_cast<std::size_t>(direction);
        bool const lower     = getSide(location) == Side::Lower;

        // centering of the field along the face normal: n is primal, a fluxE component follows
        // its E component
        auto const centering = GridLayoutT::centering(field.physicalQuantity())[dir];

        // local index of the first physical node from the face (on it if primal, half a cell
        // inside if dual)
        auto const face = lower ? layout.physicalStartIndex(field, direction)
                                : layout.physicalEndIndex(field, direction);

        // nodes k >= 2 are never cut (factor 1)
        for (std::uint32_t k = 0; k < 2; ++k)
        {
            double const factor = 1. / insideFraction(k, centering);
            detail::forEachInPlane<dimension>(field, dir, lower ? face + k : face - k,
                                              [&](auto const& ix) { field(ix) *= factor; });
        }
    }
};

} // namespace PHARE::core

#endif // PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_PARTICLE_BOUNDARY_CONDITION_OUTFLOW_HPP
