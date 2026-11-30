#ifndef PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_PARTICLE_BOUNDARY_CONDITION_DAUGHTON_HPP
#define PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_PARTICLE_BOUNDARY_CONDITION_DAUGHTON_HPP

#include "core/boundary/boundary_defs.hpp"
#include "core/data/ions/particle_initializers/maxwellian_particle_initializer.hpp"
#include "core/numerics/boundary_condition/daughton_face_sums.hpp"
#include "core/numerics/boundary_condition/daughton_injection.hpp"
#include "core/numerics/boundary_condition/particle_boundary_condition.hpp"
#include "core/numerics/interpolator/interpolator.hpp"
#include "core/utilities/box/box_spans.hpp"
#include "core/utilities/random.hpp"
#include "core/def.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHARE::core
{
/** @brief The options of a Daughton open face (see ParticleBoundaryConditionDaughton). */
struct DaughtonOptions
{
    double tauR = 3.; //!< memory of the time filter, in dx / vth
    double tauT = 5.; //!< memory of the pull, in dx / vth; +infinity: no pull
    bool frozen = false; //!< inject the given state, no fit (the "exact" reference)
};


/**
 * @brief Open face with the Daughton, Scudder & Karimabadi 2006 injection (Sec. II.A), for one
 * population.
 *
 * Particles leave freely through the face (the updater drops them). Particles come in from a
 * drifting Maxwellian fitted to the plasma just inside the face, relaxed in time and pulled
 * toward the given outside state. The pieces are in daughton_injection.hpp; this class holds
 * the state between steps and calls them at the right moments:
 *
 *     StepStart         fit: 10 sums of the domain particles at nodes 1 and 2 -> box9 ->
 *                       relax (tau_R) -> pull (tau_T); then draw the particles that come in
 *                       during the step (count, velocity), and place them outside the face where
 *                       they are at the start of the step (entry b): PHARE's two pushes bring
 *                       them in, with E and B
 *     PredictedMoments  deposit the ghost layer (deposit-only particles beyond the face, drawn
 *                       from the fit: they fill the outer half of the face node)
 *     Refill            erase the particles drawn at StepStart that did not come in
 *     Moments           deposit the ghost layer
 *     Leavers           hand the strays to the neighbour
 *
 * The fit sees the particles that came in during the last step (fitting before injecting
 * collapsed T to 0.17 in the sandbox). It is made at StepStart, after the particle exchange:
 * at Leavers, the particles crossing a patch end along the face (also a periodic one) were in
 * transit, and the end nodes read ~10 % low (step 4: box mass -1.2 %).
 *
 * Along the face, each patch draws for its own face cells only. The state of a cell is the mean
 * of the states of its face nodes; its particles are uniform across the cell.
 *
 * What is kept between steps, per face node or face cell, keyed by its AMR index (the same for
 * any patch layout):
 * - the relaxed sums of each face node (10 numbers);
 * - the counter's remainder of each face cell (Eq. 8).
 * A node or cell met for the first time (start, restart, regrid onto another rank) starts from
 * the target sums and a random remainder (D5): the pull brings it back within a few tau_T.
 *
 * Known gaps, for later steps of the plan:
 * - patch borders along the face: a node on a border sees only this patch's particles. The
 *   sums of a node at the end of the patch are doubled (half its order-1 hat is inside), which
 *   is exact for a uniform plasma; box9 uses the node itself for a missing neighbour. The
 *   border exchange of the sums (D8) will replace both.
 * - strays (particles entering a neighbour patch's cells): the updater deposits them in both
 *   pushes (core::FaceStrays, handsStraysOver), this condition hands them over at Leavers.
 * - interpolation orders 2 and 3: the fit still uses the order-1 hat at nodes 1 and 2.
 *
 * Units: tau_R and tau_T are given in units of dx / vth, dx the mesh size along the normal and
 * vth the target's thermal velocity along the normal.
 */
template<typename ParticleArrayT, typename FieldT, typename GridLayoutT>
class ParticleBoundaryConditionDaughton
    : public IParticleBoundaryCondition<ParticleArrayT, FieldT, GridLayoutT>
{
public:
    using Super     = IParticleBoundaryCondition<ParticleArrayT, FieldT, GridLayoutT>;
    using data_type = Super::data_type;
    static constexpr std::size_t dimension = Super::dimension;

    using Options = DaughtonOptions;

    /**
     * @param density, velocity, thermalVelocity the outside state: the target of the pull, the
     *        state injected in frozen mode, and the weight of the new particles (density / ppc).
     * @param population the population: name, particles per cell, seed.
     */
    ParticleBoundaryConditionDaughton(double const density, std::array<double, 3> const& velocity,
                                      std::array<double, 3> const& thermalVelocity,
                                      ParticleBoundaryInfo const& population, Options const& options)
        : density_{density}
        , velocity_{velocity}
        , thermalVelocity_{thermalVelocity}
        , options_{options}
        , nbrParticlesPerCell_{population.nbrParticlesPerCell}
        , seed_{MaxwellianParticleInitializer<ParticleArrayT, GridLayoutT>::baseSeed(
              population.seed)}
        , populationKey_{fnv1a64(population.name)}
        , target_{daughton::maxwellianSums(density, velocity, thermalVelocity)}
    {
        auto const refuse = [&](std::string const& what, double const value) {
            std::ostringstream message;
            message << "Daughton open boundary: population '" << population.name << "': " << what
                    << ", got " << value << ".";
            throw std::runtime_error(message.str());
        };
        if (nbrParticlesPerCell_ == 0)
            refuse("it has no particles per cell", 0.);
        if (!std::isfinite(density_) or !(density_ > 0.))
            refuse("the density must be a finite positive number", density_);
        for (std::size_t c = 0; c < 3; ++c)
        {
            if (!std::isfinite(velocity_[c]))
                refuse("the velocity must be finite (component " + std::to_string(c) + ")",
                       velocity_[c]);
            // the flux (Eq. 7) and the unit of tau need a thermal spread along the normal, and
            // the conditional draws (Eqs. 11, 13) a positive-definite pressure
            if (!std::isfinite(thermalVelocity_[c]) or !(thermalVelocity_[c] > 0.))
                refuse("the thermal velocity must be finite and positive (component "
                           + std::to_string(c) + ")",
                       thermalVelocity_[c]);
        }
        if (!std::isfinite(options_.tauR) or options_.tauR < 0.)
            refuse("tau_R must be finite and not negative", options_.tauR);
        if (std::isnan(options_.tauT) or !(options_.tauT > 0.))
            refuse("tau_T must be positive (+infinity: no pull)", options_.tauT);
    }

    NO_DISCARD double density() const { return density_; }
    NO_DISCARD std::array<double, 3> const& velocity() const { return velocity_; }
    NO_DISCARD std::array<double, 3> const& thermalVelocity() const { return thermalVelocity_; }
    NO_DISCARD Options const& options() const { return options_; }

    /** @brief The relaxed sums of a face node, or the target if it was never fitted. */
    NO_DISCARD daughton::Sums nodeState(std::array<int, dimension> const& node) const
    {
        auto const it = nodes_.find(node);
        return it == nodes_.end() ? target_ : it->second.sums;
    }

    ParticleBoundaryConditionType getType() const override
    {
        return ParticleBoundaryConditionType::Daughton;
    }

    //! only the patch that owns a face cell draws for it: its strays have no twin
    bool handsStraysOver() const override { return true; }

    //! the fit reads the border-summed 10 sums of the face nodes (frozen: no fit)
    bool usesFaceSums() const override { return !options_.frozen; }

    bool actsAt(ParticleBoundaryStage const stage) const override
    {
        switch (stage)
        {
            case ParticleBoundaryStage::StepStart:
            case ParticleBoundaryStage::PredictedMoments:
            case ParticleBoundaryStage::Refill:
            case ParticleBoundaryStage::Moments:
            case ParticleBoundaryStage::Leavers: return true;
            case ParticleBoundaryStage::Init:
            case ParticleBoundaryStage::PredictedRefill: return false;
        }
        return false;
    }

    void apply(ParticleBoundaryStage const stage, data_type& data, BoundaryLocation const location,
               Box<int, dimension> const& ghostBox, GridLayoutT const& gridLayout,
               double const time, double const dt) override
    {
        Face const face{location, gridLayout};

        switch (stage)
        {
            case ParticleBoundaryStage::StepStart:
                // fit first: after the particle exchange the domain holds exactly this patch's
                // particles, the ones that came in during the last step included. At Leavers,
                // the particles crossing a patch end along the face were still in transit
                // (patchGhostParticles): the end nodes read ~10 % low (step 4, 2026-11-30)
                if (!options_.frozen and dt > 0.)
                    fit_(data, face, ghostBox, gridLayout, time, dt);
                inject_(data.levelGhostParticles, face, ghostBox, gridLayout, time, dt);
                break;
            case ParticleBoundaryStage::PredictedMoments:
            case ParticleBoundaryStage::Moments:
                depositGhostLayer_(data, face, ghostBox, gridLayout, time);
                break;
            case ParticleBoundaryStage::Refill:
                // the particles drawn at StepStart that are still beyond the face did not come
                // in. Those in a neighbour's cells (strays) are not in this box: Leavers
                data.levelGhostParticles.erase_in(ghostBox);
                break;
            case ParticleBoundaryStage::Leavers:
            {
                // strays: new particles the real push took into a neighbour's cells. This patch
                // holds the only copy (no other patch drew them): hand them to the neighbour,
                // through the particle exchange (as the open condition does)
                auto& stock = data.levelGhostParticles;
                for (auto const& strays : strayBoxes(ghostBox, gridLayout.AMRBox()))
                {
                    stock.export_particles(strays, data.patchGhostParticles);
                    stock.erase_in(strays);
                }
                break;
            }
            case ParticleBoundaryStage::Init:
            case ParticleBoundaryStage::PredictedRefill: break; // does not act then
        }
    }

private:
    using Point         = std::array<int, dimension>;
    using particle_type = ParticleArrayT::value_type;
    using interpolator_type
        = Interpolator<dimension, GridLayoutT::options.interp_order>;

    /** @brief Where the face is, on one patch, in AMR indices (cells and primal nodes). */
    struct Face
    {
        Face(BoundaryLocation const location, GridLayoutT const& layout)
            : normal{static_cast<std::size_t>(getDirection(location))}
            , inward{getSide(location) == Side::Lower ? 1 : -1}
            , box{layout.AMRBox()}
            , node{inward > 0 ? box.lower[normal] : box.upper[normal] + 1}
            , firstCell{inward > 0 ? box.lower[normal] : box.upper[normal]}
            , dx{layout.meshSize()[normal]}
        {
        }

        std::size_t normal; //!< 0, 1, 2: x, y, z
        int inward;         //!< +1 on a lower face, -1 on an upper face
        Box<int, dimension> box;
        int node;      //!< index along the normal of the primal nodes on the face
        int firstCell; //!< index along the normal of the cells just inside
        double dx;     //!< mesh size along the normal

        //! the cells just inside the face, over the patch
        Box<int, dimension> insideCells() const
        {
            auto cells           = box;
            cells.lower[normal] = firstCell;
            cells.upper[normal] = firstCell;
            return cells;
        }

        //! the face nodes of the patch (normal index = node), one more than cells along the face
        Box<int, dimension> faceNodes() const
        {
            auto nodes = box;
            for (std::size_t d = 0; d < dimension; ++d)
                nodes.upper[d] += 1;
            nodes.lower[normal] = node;
            nodes.upper[normal] = node;
            return nodes;
        }
    };

    struct NodeState
    {
        daughton::Sums sums;
        double fitTime = std::numeric_limits<double>::quiet_NaN(); //!< time of the last fit
    };

    //! time in units of dx / vth along the normal -> PHARE time
    double toTime_(double const tau, Face const& face) const
    {
        return tau * face.dx / thermalVelocity_[face.normal];
    }

    //! the state injected by a face cell: the mean of its face nodes, or the target if frozen
    daughton::Moments cellMoments_(Point const& cell, Face const& face) const
    {
        if (options_.frozen)
            return daughton::safe(daughton::toMoments(target_));

        daughton::Sums sum;
        std::size_t count = 0;
        // the 2^(dim-1) corners of the cell's face: offsets 0 or 1 along each tangent
        for (std::size_t corner = 0; corner < (1u << dimension); ++corner)
        {
            if (corner & (1u << face.normal))
                continue;
            Point node = cell;
            node[face.normal] = face.node;
            for (std::size_t d = 0; d < dimension; ++d)
                if (d != face.normal and (corner & (1u << d)))
                    node[d] += 1;
            sum += nodeState(node);
            ++count;
        }
        return daughton::safe(daughton::toMoments((1. / count) * sum));
    }

    //! the random generator of one cell at one moment: keyed like the inflow's draws, plus a tag
    SplitMix64 generator_(Point const& cell, double const time, std::uint64_t const tag,
                          GridLayoutT const& layout) const
    {
        auto const seed
            = hash_combine(hash_combine(seed_, std::bit_cast<std::uint64_t>(time)), tag);
        return SplitMix64{cell_key(seed, populationKey_, layout.levelNumber(), cell)};
    }

    static constexpr std::uint64_t injectTag_    = 0x1;
    static constexpr std::uint64_t ghostTag_     = 0x2;
    static constexpr std::uint64_t remainderTag_ = 0x3;

    /**
     * @brief StepStart: for each face cell of the patch, count the particles that come in during
     * the step (Eqs. 7, 8), draw their crossing velocity (Eqs. 9, 11, 13) and where they cross,
     * and place each one where it is at the start of the step (entry b), in @p stock.
     *
     * A particle whose start is not in @p ghostBox (a very fast one, or one that starts beyond
     * the end of the face) is not added: Refill would not find it again.
     */
    void inject_(ParticleArrayT& stock, Face const& face, Box<int, dimension> const& ghostBox,
                 GridLayoutT const& layout, double const time, double const dt)
    {
        if (!(dt > 0.))
            return;

        double const weight = density_ / nbrParticlesPerCell_;
        auto const meshSize = layout.meshSize();
        std::uniform_real_distribution<double> uniform{0., 1.};
        std::normal_distribution<double> gauss{0., 1.};

        for_each_point(face.insideCells(), [&](auto const& point) {
            Point cell;
            for (std::size_t d = 0; d < dimension; ++d)
                cell[d] = point[d];

            auto const m   = cellMoments_(cell, face);
            double const n = m.n;
            double const Vt
                = std::sqrt(2. * m.P[daughton::pairIndex(face.normal, face.normal)] / n);
            double const flux = daughton::inwardFlux(n, face.inward * m.U[face.normal], Vt);
            auto const nbrNew
                = counter_(cell, layout).take(daughton::expectedCount(flux, dt, face.dx, weight));
            if (nbrNew == 0)
                return;

            auto gen = generator_(cell, time, injectTag_, layout);
            for (std::uint64_t i = 0; i < nbrNew; ++i)
            {
                double const u = uniform(gen), z1 = gauss(gen), z2 = gauss(gen);
                double const r = uniform(gen);
                auto const v   = daughton::crossingVelocity(m, face.normal,
                                                            static_cast<double>(face.inward), u,
                                                            z1, z2);
                // where it crosses, in cell units: on the face, uniform across the cell
                std::array<double, dimension> crossing;
                for (std::size_t d = 0; d < dimension; ++d)
                    crossing[d] = d == face.normal ? face.node : cell[d] + uniform(gen);
                // v in cells per unit time, so startPosition works in cell units
                std::array<double, 3> vCells{};
                for (std::size_t d = 0; d < dimension; ++d)
                    vCells[d] = v[d] / meshSize[d];
                auto const start = daughton::startPosition<dimension>(crossing, vCells, r, dt);

                Point iCell;
                std::array<double, dimension> delta;
                for (std::size_t d = 0; d < dimension; ++d)
                {
                    iCell[d] = static_cast<int>(std::floor(start[d]));
                    delta[d] = std::min(start[d] - iCell[d], std::nextafter(1., 0.));
                }
                if (isIn(iCell, ghostBox))
                    stock.push_back(particle_type{weight, iCell, delta, v});
            }
        });
    }

    //! the counter of a face cell; a new one starts with a random remainder (no bias on the mean)
    daughton::InjectionCounter& counter_(Point const& cell, GridLayoutT const& layout)
    {
        auto [it, isNew] = counters_.try_emplace(cell);
        if (isNew)
        {
            auto gen = generator_(cell, 0., remainderTag_, layout);
            it->second.remainder = std::uniform_real_distribution<double>{0., 1.}(gen);
        }
        return it->second;
    }

    /**
     * @brief PredictedMoments, Moments: deposit the ghost layer, ppc particles per ghost cell in
     * front of the patch's own cells, drawn from the full Maxwellian of the face cell in front of
     * which they are. They are never pushed and never kept: they only complete the face node.
     */
    void depositGhostLayer_(data_type& data, Face const& face, Box<int, dimension> const& ghostBox,
                            GridLayoutT const& layout, double const time)
    {
        auto const ownBox = frontOfOwnCells(ghostBox, layout.AMRBox());
        toDeposit_.clear();
        toDeposit_.reserve(ownBox.size() * nbrParticlesPerCell_);

        std::normal_distribution<double> gauss{0., 1.};
        ParticleDeltaDistribution<double> deltaDistrib;

        for_each_point(ownBox, [&](auto const& point) {
            Point ghostCell;
            for (std::size_t d = 0; d < dimension; ++d)
                ghostCell[d] = point[d];
            Point cell          = ghostCell;
            cell[face.normal]   = face.firstCell;
            auto const m        = cellMoments_(cell, face);
            double const weight = m.n / nbrParticlesPerCell_;

            auto gen = generator_(ghostCell, time, ghostTag_, layout);
            for (std::uint32_t i = 0; i < nbrParticlesPerCell_; ++i)
            {
                double const zn = gauss(gen), z1 = gauss(gen), z2 = gauss(gen);
                auto const v    = daughton::maxwellianVelocity(m, face.normal, zn, z1, z2);
                auto const delta
                    = for_N_make_array<dimension>([&](auto) { return deltaDistrib(gen); });
                toDeposit_.push_back(particle_type{weight, ghostCell, delta, v});
            }
        });
        interpolator_(toDeposit_, data.density, data.flux, layout);
    }

    /**
     * @brief StepStart: measure the 10 sums of the domain particles at nodes 1 and 2 inside the
     * face, with the order-1 hat, filter them (box9), relax them (Eq. 5) and pull them toward
     * the target, node by node.
     */
    /**
     * @brief The filtered 10 sums of each face node of the patch, from this patch's domain
     * particles only (no sum fields given: unit tests, or a run without them). A node at an end of
     * the patch along the face sees half its hat: doubled. box9 clamps at the patch ends.
     */
    std::vector<daughton::Sums> measureFromParticles_(ParticleArrayT const& domain,
                                                      Face const& face) const
    {
        auto const nodes = face.faceNodes();
        std::size_t const nbrNodes = nodes.size();

        // node j of the face <-> flat index of nodes; layer 0 = node 1, layer 1 = node 2
        auto const flat = [&](Point const& node) {
            std::size_t index = 0;
            for (std::size_t d = 0; d < dimension; ++d)
                index = index * (nodes.upper[d] - nodes.lower[d] + 1) + (node[d] - nodes.lower[d]);
            return index;
        };
        std::array<std::vector<daughton::Sums>, 2> layer{std::vector<daughton::Sums>(nbrNodes),
                                                         std::vector<daughton::Sums>(nbrNodes)};
        // node 2 is all inside only if the patch has 3 cells along the normal
        bool const useNode2 = face.box.shape()[face.normal] >= 3;

        auto const hat = [](double const distance) {
            return std::max(0., 1. - std::abs(distance));
        };

        for (auto const& particle : domain)
        {
            std::array<double, dimension> x;
            for (std::size_t d = 0; d < dimension; ++d)
                x[d] = particle.iCell[d] + particle.delta[d];

            for (int l = 0; l < 2; ++l)
            {
                double const wn = hat(x[face.normal] - (face.node + face.inward * (l + 1)));
                if (wn == 0.)
                    continue;
                // the 2^(dim-1) face nodes around the particle along the face
                for (std::size_t corner = 0; corner < (1u << dimension); ++corner)
                {
                    if (corner & (1u << face.normal))
                        continue;
                    Point node;
                    double w = wn;
                    for (std::size_t d = 0; d < dimension; ++d)
                    {
                        if (d == face.normal)
                        {
                            node[d] = face.node;
                            continue;
                        }
                        int const below = static_cast<int>(std::floor(x[d]));
                        node[d]         = below + ((corner >> d) & 1u);
                        w *= hat(x[d] - node[d]);
                    }
                    if (w > 0. and isIn(node, nodes))
                        layer[l][flat(node)].add(w * particle.weight, particle.v);
                }
            }
        }

        // box9, part along the normal; a node at an end of the patch along the face has only
        // half its hat inside the patch: double it per such direction (exact for a uniform
        // plasma, until the border exchange of the sums)
        std::vector<daughton::Sums> measured(nbrNodes);
        for_each_point(nodes, [&](auto const& point) {
            Point node;
            for (std::size_t d = 0; d < dimension; ++d)
                node[d] = point[d];
            double coverage = 1.;
            for (std::size_t d = 0; d < dimension; ++d)
                if (d != face.normal and (node[d] == nodes.lower[d] or node[d] == nodes.upper[d]))
                    coverage *= 2.;
            auto const i = flat(node);
            measured[i]  = coverage
                          * daughton::normalBlend(layer[0][i], useNode2 ? layer[1][i] : layer[0][i]);
        });

        // box9, part along the face: (1/4, 1/2, 1/4) along each tangent, one after the other;
        // a missing neighbour (end of the patch) is the node itself
        for (std::size_t d = 0; d < dimension; ++d)
        {
            if (d == face.normal)
                continue;
            auto const before = measured;
            for_each_point(nodes, [&](auto const& point) {
                Point node;
                for (std::size_t k = 0; k < dimension; ++k)
                    node[k] = point[k];
                Point lo = node, hi = node;
                if (node[d] > nodes.lower[d])
                    lo[d] -= 1;
                if (node[d] < nodes.upper[d])
                    hi[d] += 1;
                measured[flat(node)]
                    = daughton::faceSmooth(before[flat(lo)], before[flat(node)], before[flat(hi)]);
            });
        }

        return measured;
    }


    /**
     * @brief The filtered 10 sums of each face node of the patch, read from the sum fields: after
     * PHARE's border sums they hold every particle near the face, those of the neighbour patches
     * and those in transit included (D8). Only at a physical end of the face (no neighbour, not
     * periodic: the ghost box does not reach beyond the patch there) is a node half covered:
     * doubled there, and box9 uses the node itself for the missing one.
     */
    std::vector<daughton::Sums>
    measureFromFields_(std::array<FieldT*, daughton::nbrSums> const& sums, Face const& face,
                       Box<int, dimension> const& ghostBox, GridLayoutT const& layout) const
    {
        auto const nodes = face.faceNodes();
        bool const useNode2 = face.box.shape()[face.normal] >= 3;

        // along each tangent: is there a neighbour (or a periodic image) below, above?
        std::array<bool, dimension> below{}, above{};
        auto ext = nodes; // the face nodes, plus one beyond where a neighbour is
        for (std::size_t d = 0; d < dimension; ++d)
        {
            if (d == face.normal)
                continue;
            below[d] = ghostBox.lower[d] < face.box.lower[d];
            above[d] = ghostBox.upper[d] > face.box.upper[d];
            ext.lower[d] -= below[d] ? 1 : 0;
            ext.upper[d] += above[d] ? 1 : 0;
        }
        auto const flatIn = [](Box<int, dimension> const& box, Point const& node) {
            std::size_t index = 0;
            for (std::size_t d = 0; d < dimension; ++d)
                index = index * (box.upper[d] - box.lower[d] + 1) + (node[d] - box.lower[d]);
            return index;
        };
        auto const toPoint = [](auto const& point) {
            Point node;
            for (std::size_t d = 0; d < dimension; ++d)
                node[d] = point[d];
            return node;
        };

        // box9, part along the normal, on the extended nodes
        std::vector<daughton::Sums> values(ext.size());
        for_each_point(ext, [&](auto const& point) {
            auto const node = toPoint(point);
            auto n1 = node, n2 = node;
            n1[face.normal] = face.node + face.inward;
            n2[face.normal] = face.node + 2 * face.inward;
            auto const s1   = daughton::readSums(sums, layout, n1);
            double coverage = 1.;
            for (std::size_t d = 0; d < dimension; ++d)
                if (d != face.normal
                    and ((node[d] == nodes.lower[d] and !below[d])
                         or (node[d] == nodes.upper[d] and !above[d])))
                    coverage *= 2.;
            values[flatIn(ext, node)]
                = coverage
                  * daughton::normalBlend(s1, useNode2 ? daughton::readSums(sums, layout, n2) : s1);
        });

        // box9, part along the face, one tangent after the other; clamped at the ext ends
        for (std::size_t d = 0; d < dimension; ++d)
        {
            if (d == face.normal)
                continue;
            auto const before = values;
            for_each_point(ext, [&](auto const& point) {
                auto const node = toPoint(point);
                Point lo = node, hi = node;
                if (node[d] > ext.lower[d])
                    lo[d] -= 1;
                if (node[d] < ext.upper[d])
                    hi[d] += 1;
                values[flatIn(ext, node)] = daughton::faceSmooth(
                    before[flatIn(ext, lo)], before[flatIn(ext, node)], before[flatIn(ext, hi)]);
            });
        }

        std::vector<daughton::Sums> measured(nodes.size());
        for_each_point(nodes, [&](auto const& point) {
            auto const node              = toPoint(point);
            measured[flatIn(nodes, node)] = values[flatIn(ext, node)];
        });
        return measured;
    }


    /**
     * @brief StepStart: the filtered 10 sums of each face node (measureFromFields_ when the sum
     * fields are given, measureFromParticles_ otherwise), relaxed (Eq. 5) and pulled toward the
     * target, node by node.
     */
    void fit_(data_type const& data, Face const& face, Box<int, dimension> const& ghostBox,
              GridLayoutT const& layout, double const time, double const dt)
    {
        auto const nodes = face.faceNodes();
        auto const flat  = [&](Point const& node) {
            std::size_t index = 0;
            for (std::size_t d = 0; d < dimension; ++d)
                index = index * (nodes.upper[d] - nodes.lower[d] + 1) + (node[d] - nodes.lower[d]);
            return index;
        };
        auto const measured = data.sums[0] ? measureFromFields_(data.sums, face, ghostBox, layout)
                                           : measureFromParticles_(data.domainParticles, face);

        // Eq. 5 and the pull. A node shared by two patches of this rank is fitted once per
        // step, by the first patch that reaches it
        double const R = daughton::relaxFraction(dt, toTime_(options_.tauR, face));
        double const P = daughton::relaxFraction(dt, toTime_(options_.tauT, face));
        for_each_point(nodes, [&](auto const& point) {
            Point node;
            for (std::size_t d = 0; d < dimension; ++d)
                node[d] = point[d];
            auto [it, isNew] = nodes_.try_emplace(node, NodeState{target_});
            auto& state      = it->second;
            if (state.fitTime == time)
                return;
            state.sums    = daughton::pull(daughton::relax(state.sums, measured[flat(node)], R),
                                           target_, P);
            state.fitTime = time;
        });
    }

    double density_;
    std::array<double, 3> velocity_;
    std::array<double, 3> thermalVelocity_;
    Options options_;
    std::uint32_t nbrParticlesPerCell_;
    std::uint64_t seed_;          //!< key base, drawn once if the population has no seed
    std::uint64_t populationKey_; //!< two populations must not get the same particles
    daughton::Sums target_;       //!< the sums of the given outside state

    //! one condition serves every patch of its face on this rank: states keyed by AMR index
    std::map<Point, NodeState> nodes_;                     //!< per face node
    std::map<Point, daughton::InjectionCounter> counters_; //!< per face cell

    std::vector<particle_type> toDeposit_; //!< the ghost layer, kept to reuse its memory
    interpolator_type interpolator_;
};

} // namespace PHARE::core

#endif // PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_PARTICLE_BOUNDARY_CONDITION_DAUGHTON_HPP
