#ifndef PHARE_CORE_NUMERICS_MASK_LAYER_HPP
#define PHARE_CORE_NUMERICS_MASK_LAYER_HPP


#include "core/data/grid/gridlayoutdefs.hpp"
#include "core/numerics/boundary_condition/face_profile.hpp"
#include "core/utilities/point/point.hpp"

#include "initializer/data_provider.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>


namespace PHARE::core
{
/**
 * @brief A mask layer next to a hybrid inflow face: B = B0 + B1, with B0 the field of the wind
 * (the face's B). After each step, in the layer, the tangential components of B1 are multiplied
 * by F < 1; B0 and the normal component are never touched (Li, Fu & Dorfman 2022, ApJ 924 33,
 * doi 10.3847/1538-4357/ac32c0, after Umeda et al. 2001):
 *
 *     B_t  <-  B0_t + F(d) (B_t - B0_t)       F(d) = 1 - strength (1 - d/L)^2     (d < L)
 *
 *        F │ 1 ───────╮
 *          │            ╲
 *          │              ╲ 1 - strength
 *          └──────────┼────┼──► x
 *               inner edge  face
 *
 * B0 (and the wind n0, V0 of the ion mask) are those of the face: numbers, or functions
 * f(x, y[, z], t) read at the masked point and time (FaceProfile).
 *
 * d is the distance of a B point to the face, L the thickness (lengths measured from the AMR
 * index 0, like GridLayout::fieldNodeCoordinates, so every level sees the same layer). Li 2022
 * uses strength = r^2 = 0.01 and L = 5 d_i. The wind brings B1 = 0, so the mask leaves the wind
 * alone and eats the waves that go back toward the face.
 *
 * Time: `strength` is per level-0 step. A level advancing by dt applies F^(dt / dt0), so every
 * level is masked at the same rate per unit time (a level-1 step is half a level-0 step).
 *
 * div B: masking B_t alone would add (F - 1) ∂_t B1_t to div B at every step, and Faraday never
 * removes it (up to 29 % of B0/dx in the Daughton runs, 2026-12-18). So in 2D the in-plane B_t is
 * masked as the curl of a potential (curlMask_, after GLaDOS's D6 runs), which changes B_n too and
 * keeps the discrete div B to round-off. 1D: B_y, B_z directly (div B does not see them). 2D: B_z
 * directly. 3D: not written.
 */
//! the wind of one ion population at a masked face (n0, V0), for the ion mask
template<std::size_t dim>
struct MaskWind
{
    std::string population;
    FaceProfile<dim> density;
    std::array<FaceProfile<dim>, 3> velocity;
};


template<std::size_t dim>
struct MaskLayer
{
    std::size_t direction;              //!< 0, 1, 2: normal of the face
    bool lower;                         //!< the lower face of the direction, else the upper one
    double face;                        //!< position of the face along the direction
    double thickness;                   //!< L, > 0
    double strength;                    //!< 1 - F at the face, in (0, 1]
    std::array<FaceProfile<dim>, 3> B0; //!< field of the wind (the face's B)
    //! wind populations whose ions are masked too; empty: B only
    std::vector<MaskWind<dim>> winds{};

    //! F at a position along the normal: 1 beyond the inner edge, 1 - strength at and beyond
    //! the face
    double factor(double const x) const
    {
        double const d = lower ? x - face : face - x;
        if (d >= thickness)
            return 1.;
        double const r = d <= 0. ? 1. : 1. - d / thickness;
        return 1. - strength * r * r;
    }

    //! true if the layer overlaps the patch @p box (one node of margin on each side)
    template<typename Box, typename MeshSize>
    bool reaches(Box const& box, MeshSize const& dl) const
    {
        auto const lo = (box.lower[direction] - 1) * dl[direction];
        auto const up = (box.upper[direction] + 2) * dl[direction];
        return lower ? lo < face + thickness and up >= face : up > face - thickness and lo <= face;
    }

    MaskLayer static FROM(initializer::PHAREDict const& dict)
    {
        auto const direction = dict["direction"].template to<int>();
        auto const thickness = dict["thickness"].template to<double>();
        auto const strength  = dict["strength"].template to<double>();
        if (direction < 0 or direction > 2)
            throw std::runtime_error("MaskLayer: direction must be 0, 1 or 2, got "
                                     + std::to_string(direction));
        if (!(thickness > 0.))
            throw std::runtime_error("MaskLayer: thickness must be > 0, got "
                                     + std::to_string(thickness));
        if (!(strength > 0. and strength <= 1.))
            throw std::runtime_error("MaskLayer: strength must be in (0, 1], got "
                                     + std::to_string(strength));
        std::vector<MaskWind<dim>> winds;
        if (dict.contains("winds"))
        {
            auto const& all = dict["winds"];
            auto const nbr  = all["count"].template to<std::size_t>();
            for (std::size_t i = 0; i < nbr; ++i)
            {
                auto const& w = all[std::to_string(i)];
                winds.push_back({w["population"].template to<std::string>(),
                                 faceProfile<dim>(w["density"]), faceProfiles<dim>(w, "velocity")});
            }
        }
        return {static_cast<std::size_t>(direction),
                dict["lower"].template to<bool>(),
                dict["face"].template to<double>(),
                thickness,
                strength,
                faceProfiles<dim>(dict, "B0"),
                std::move(winds)};
    }
};


template<std::size_t dim>
struct MaskLayers
{
    std::vector<MaskLayer<dim>> layers{};
    double timeStep = 0.; //!< dt0, the level-0 step; 0: F is applied once per call

    //! the exponent of F for a step of @p dt: dt / dt0 (1 without dt0)
    double steps(double const dt) const { return timeStep > 0. ? dt / timeStep : 1.; }

    bool empty() const { return layers.empty(); }

    //! true if a layer masks the ions too
    bool masksIons() const
    {
        return std::any_of(layers.begin(), layers.end(),
                           [](auto const& layer) { return !layer.winds.empty(); });
    }

    //! reads "mask_layers" in @p algo (the dict of simulation/algo); none if absent
    MaskLayers static FROM(initializer::PHAREDict const& algo)
    {
        MaskLayers out;
        if (!algo.contains("mask_layers"))
            return out;
        auto const& all = algo["mask_layers"];
        auto const nbr  = all["count"].template to<std::size_t>();
        for (std::size_t i = 0; i < nbr; ++i)
            out.layers.push_back(MaskLayer<dim>::FROM(all[std::to_string(i)]));
        if (all.contains("time_step"))
            out.timeStep = all["time_step"].template to<double>();
        return out;
    }

    /** @brief masks the tangential B1 of @p B on the domain nodes of @p layout's patch (ghosts are
     *  refilled by the caller). Layers of two faces multiply at a corner. A patch far from every
     *  layer is left untouched. @p steps: the exponent of F (see steps()); @p time: the time
     *  B0 is read at. */
    template<typename GridLayout, typename VecField>
    void operator()(GridLayout const& layout, VecField& B, double const steps = 1.,
                    double const time = 0.) const
    {
        static_assert(GridLayout::dimension == dim);
        constexpr auto dimension = GridLayout::dimension;
        auto const box           = layout.AMRBox();
        auto const dl            = layout.meshSize();

        for (auto const& layer : layers)
        {
            if (layer.direction >= dimension)
                throw std::runtime_error("MaskLayer: a layer along direction "
                                         + std::to_string(layer.direction) + " in a "
                                         + std::to_string(dimension) + "D simulation");
            if (!layer.reaches(box, dl))
                continue;
            if constexpr (dimension == 3)
                // shortcut: the div-free mask needs a potential along both tangential directions
                // in 3D; write it when a 3D run needs a mask
                throw std::runtime_error(
                    "MaskLayer: the div-free mask is written for 1D and 2D only");
            maskDirect(layer, layout, B, steps, time);
            if constexpr (dimension == 2)
                curlMask_(layer, layout, B, steps, time);
        }
    }


    /** @brief the components masked directly (no potential): B_y, B_z in 1D, B_z in 2D */
    template<typename GridLayout, typename VecField>
    static void maskDirect(MaskLayer<dim> const& layer, GridLayout const& layout, VecField& B,
                           double const steps, double const time)
    {
        constexpr auto dimension = GridLayout::dimension;
        auto const d             = layer.direction;
        for (auto const c : {Component::X, Component::Y, Component::Z})
        {
            auto const ic = static_cast<std::size_t>(c);
            if (ic == d or (dimension == 2 and ic < 2))
                continue; // B_n and the in-plane B_t: curlMask_
            auto& Bc       = B(c);
            auto const& b0 = layer.B0[ic];
            auto const xOf = [&](auto const&... ijk) {
                return layout.fieldNodeCoordinates(Bc,
                                                   layout.localToAMR(Point{ijk...}.as_signed()));
            };
            if (b0.isUniform())
            {
                auto const b0c = b0.uniformValue();
                layout.evalOnBox(Bc, [&](auto const&... ijk) {
                    auto const F = std::pow(layer.factor(xOf(ijk...)[d]), steps);
                    if (F < 1.)
                        Bc(ijk...) = b0c + F * (Bc(ijk...) - b0c);
                });
                continue;
            }
            // B0 a function: read it once at the masked nodes, then mask them in the same order
            typename FaceProfile<dim>::points_type points;
            layout.evalOnBox(Bc, [&](auto const&... ijk) {
                auto const x = xOf(ijk...);
                if (layer.factor(x[d]) < 1.)
                    for (std::size_t k = 0; k < dim; ++k)
                        points[k].push_back(x[k]);
            });
            if (points[0].empty())
                continue;
            auto const b0Values = b0.at(points, time);
            std::size_t node    = 0;
            layout.evalOnBox(Bc, [&](auto const&... ijk) {
                auto const f = layer.factor(xOf(ijk...)[d]);
                if (!(f < 1.))
                    return;
                auto const F   = std::pow(f, steps);
                auto const b0c = b0Values[node++];
                Bc(ijk...)     = b0c + F * (Bc(ijk...) - b0c);
            });
        }
    }


    /** @brief 2D, normal d, in-plane tangential t: the summed dl_d dB_t of one layer over a range
     *  of cells (the whole level, or one patch), [t node][layer cell along d]. Each entry is
     *  written by ONE patch (curlContribute), then the tables of every rank are summed (the
     *  solver: mpi::sumInPlace), and every patch builds Phi from the same numbers in the same
     *  order (curlApply): the two copies of a node on a patch border get bitwise equal values,
     *  which matters because PHARE never resyncs them. */
    struct CurlTable
    {
        int tLo = 0, tUp = -1; //!< cells along t covered (AMR indices)
        bool periodic = false; //!< along t: node tUp + 1 is node tLo
        int k0 = 0, nC = 0;    //!< layer cells along d: k0 .. k0 + nC - 1 (AMR indices)
        std::vector<double> sum{};

        int nodes() const { return tUp - tLo + 1 + (periodic ? 0 : 1); }
        int node(int const tGlobal) const // table row of the AMR primal node tGlobal
        {
            int const n = tUp - tLo + 1;
            return periodic ? ((tGlobal - tLo) % n + n) % n : tGlobal - tLo;
        }
        double& at(int const row, int const k) { return sum[row * nC + (k - k0)]; }
        double at(int const row, int const k) const { return sum[row * nC + (k - k0)]; }
    };

    //! an empty table for @p layer over cells [lo, up] (AMR indices, cells along each direction)
    static CurlTable curlTable(MaskLayer<dim> const& layer, std::array<int, 2> const& lo,
                               std::array<int, 2> const& up, double const dlNormal,
                               bool const periodicAlongT)
    {
        auto const d = layer.direction;
        auto const t = 1 - d;
        CurlTable table{lo[t], up[t], periodicAlongT};
        int kFirst = up[d] + 1, kLast = lo[d] - 1;
        for (int k = lo[d]; k <= up[d]; ++k)
            if (layer.factor((k + 0.5) * dlNormal) < 1.)
            {
                kFirst = std::min(kFirst, k);
                kLast  = std::max(kLast, k);
            }
        table.k0 = kFirst;
        table.nC = std::max(0, kLast - kFirst + 1);
        table.sum.assign(static_cast<std::size_t>(table.nodes() * table.nC), 0.);
        return table;
    }

    /** @brief adds dl_d dB_t of the B_t nodes this patch owns to @p table: the layer cells of
     *  the patch along d, the nodes [lower_t, upper_t] along t (and upper_t + 1 when it is the
     *  last node of a non periodic table). dB_t = (F^steps - 1)(B_t - B0_t), B0 read at @p time. */
    template<typename GridLayout, typename VecField>
    static void curlContribute(MaskLayer<dim> const& layer, GridLayout const& layout,
                               VecField const& B, double const steps, double const time,
                               CurlTable& table)
    {
        auto const d   = layer.direction;
        auto const t   = 1 - d;
        auto const box = layout.AMRBox();
        auto const dl  = layout.meshSize();
        auto const& Bt = B(t == 0 ? Component::X : Component::Y);
        int const p0t  = layout.physicalStartIndex(QtyCentering::primal, static_cast<Direction>(t));
        int const q0d  = layout.physicalStartIndex(QtyCentering::dual, static_cast<Direction>(d));
        bool const lastNode = !table.periodic and box.upper[t] == table.tUp;

        // the owned layer B_t nodes, (t node, cell along d), in one order
        std::vector<std::array<int, 2>> nodes;
        for (int tG = box.lower[t]; tG <= box.upper[t] + (lastNode ? 1 : 0); ++tG)
            for (int k = std::max(box.lower[d], table.k0);
                 k <= std::min(box.upper[d], table.k0 + table.nC - 1); ++k)
                if (layer.factor((k + 0.5) * dl[d]) < 1.)
                    nodes.push_back({tG, k});
        if (nodes.empty())
            return;

        auto const& b0 = layer.B0[t];
        std::vector<double> b0t(nodes.size(), b0.isUniform() ? b0.uniformValue() : 0.);
        if (!b0.isUniform())
        {
            typename FaceProfile<dim>::points_type points;
            for (auto const& [tG, k] : nodes)
            {
                points[d].push_back((k + 0.5) * dl[d]);
                points[t].push_back(tG * dl[t]);
            }
            b0t = b0.at(points, time);
        }
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            auto const [tG, k] = nodes[i];
            auto const it      = static_cast<std::uint32_t>(p0t + tG - box.lower[t]);
            auto const jd      = static_cast<std::uint32_t>(q0d + k - box.lower[d]);
            double const b     = d == 1 ? Bt(it, jd) : Bt(jd, it);
            double const F     = std::pow(layer.factor((k + 0.5) * dl[d]), steps);
            double const z     = b0t[i];
            table.at(table.node(tG), k) += dl[d] * ((z + F * (b - z)) - b);
        }
    }

    /** @brief Phi from the summed @p table (Phi = 0 beyond the inner edge, summed toward the
     *  face, in the same order on every patch), then on this patch's domain nodes
     *
     *      B_t += d_d Phi   (= the mask's dB_t)        B_n -= d_t Phi
     *
     *  On the Yee mesh d_t(d_d Phi) - d_d(d_t Phi) = 0 term by term: div B is unchanged. */
    template<typename GridLayout, typename VecField>
    static void curlApply(MaskLayer<dim> const& layer, GridLayout const& layout, VecField& B,
                          CurlTable const& table)
    {
        if (table.nC == 0)
            return;
        auto const d    = layer.direction;
        auto const t    = 1 - d;
        auto const box  = layout.AMRBox();
        auto const dl   = layout.meshSize();
        auto& Bt        = B(t == 0 ? Component::X : Component::Y);
        auto& Bn        = B(d == 0 ? Component::X : Component::Y);
        auto const dirT = static_cast<Direction>(t);
        auto const dirD = static_cast<Direction>(d);
        int const p0t   = layout.physicalStartIndex(QtyCentering::primal, dirT);
        int const q0t   = layout.physicalStartIndex(QtyCentering::dual, dirT);
        int const p0d   = layout.physicalStartIndex(QtyCentering::primal, dirD);
        int const q0d   = layout.physicalStartIndex(QtyCentering::dual, dirD);
        int const kEnd  = table.k0 + table.nC; // one past the last layer cell
        if (layer.lower ? box.lower[d] >= kEnd : box.upper[d] + 1 <= table.k0)
            return; // the patch is beyond the inner edge: Phi = 0 on all its nodes

        // Phi at the primal d node j of table row r: the running sum from the inner edge
        int const nJ   = box.upper[d] - box.lower[d] + 2; // primal d nodes of the patch
        auto phiColumn = [&](int const r, std::vector<double>& col) {
            col.assign(static_cast<std::size_t>(nJ), 0.);
            double s = 0.;
            if (layer.lower) // inner edge at kEnd: Phi(j) = -sum_{k = j}^{kEnd - 1}
            {
                for (int k = kEnd - 1; k >= table.k0; --k)
                {
                    s -= table.at(r, k);
                    int const j = k - box.lower[d];
                    if (j >= 0 and j < nJ)
                        col[j] = s;
                }
                for (int j = 0; j < nJ and box.lower[d] + j < table.k0; ++j)
                    col[j] = s; // between the face and k0: the whole layer
            }
            else // inner edge at k0: Phi(j) = sum_{k = k0}^{j - 1}
            {
                for (int k = table.k0; k < kEnd; ++k)
                {
                    s += table.at(r, k);
                    int const j = k + 1 - box.lower[d];
                    if (j >= 0 and j < nJ)
                        col[j] = s;
                }
                for (int j = nJ - 1; j >= 0 and box.lower[d] + j > kEnd; --j)
                    col[j] = s;
            }
        };

        int const nT = box.upper[t] - box.lower[t] + 1;
        std::vector<std::vector<double>> phi(static_cast<std::size_t>(nT + 1));
        for (int it = 0; it <= nT; ++it)
            phiColumn(table.node(box.lower[t] + it), phi[it]);

        auto at = [&](auto& f, int const i_t, int const i_d) -> double& {
            auto const i = static_cast<std::uint32_t>(i_t);
            auto const j = static_cast<std::uint32_t>(i_d);
            return d == 1 ? f(i, j) : f(j, i);
        };
        for (int it = 0; it <= nT; ++it)
            for (int c = 0; c < nJ - 1; ++c)
                at(Bt, p0t + it, q0d + c) += (phi[it][c + 1] - phi[it][c]) / dl[d];
        for (int ct = 0; ct < nT; ++ct)
            for (int jd = 0; jd < nJ; ++jd)
                at(Bn, q0t + ct, p0d + jd) -= (phi[ct + 1][jd] - phi[ct][jd]) / dl[t];
    }

    /** @brief the one-patch curl mask: the patch must hold the whole layer along d (refused
     *  otherwise), Phi is summed on the patch alone. Used where no level-wide table is built
     *  (refined levels, and the unit tests). */
    template<typename GridLayout, typename VecField>
    static void curlMask_(MaskLayer<dim> const& layer, GridLayout const& layout, VecField& B,
                          double const steps, double const time)
    {
        auto const d    = layer.direction;
        auto const box  = layout.AMRBox();
        auto const dl   = layout.meshSize();
        double const lo = box.lower[d] * dl[d];
        double const up = (box.upper[d] + 1) * dl[d];
        bool const inside
            = layer.lower ? lo < layer.face + layer.thickness : up > layer.face - layer.thickness;
        if (!inside)
            return; // the patch only touches the inner edge: every F is 1 here
        bool const holds = layer.lower ? lo <= layer.face and up >= layer.face + layer.thickness
                                       : up >= layer.face and lo <= layer.face - layer.thickness;
        if (!holds)
            throw std::runtime_error(
                "MaskLayer: a patch must hold the whole mask layer along its normal, from the face "
                "to the inner edge (patch along the normal: ["
                + std::to_string(lo) + ", " + std::to_string(up) + "], layer: face "
                + std::to_string(layer.face) + ", thickness " + std::to_string(layer.thickness)
                + "); use larger patches or a thinner layer");
        auto table = curlTable(layer, {box.lower[0], box.lower[1]}, {box.upper[0], box.upper[1]},
                               dl[d], /*periodicAlongT=*/false);
        curlContribute(layer, layout, B, steps, time, table);
        curlApply(layer, layout, B, table);
    }


    /** @brief masks the ions of the wind populations in the layers, on the
     *  domain particles of @p layout's patch. Each particle at a factor F < 1 gets
     *
     *      v <- v - (1 - F) (V - V0)          w <- w (n0 + F (n - n0)) / n
     *
     *  with n = particle density and V = flux / n of its population at the particle (linear
     *  interpolation of the primal moments), n0, V0 the wind of the face: the bulk departure
     *  from the wind is damped by F, the thermal spread is kept. Called before the final push of
     *  a step, which then deposits moments that agree with the masked particles. @p steps: the
     *  exponent of F (see steps()); @p time: the time n0 and V0 are read at. */
    template<typename GridLayout, typename Ions>
    void maskIons(GridLayout const& layout, Ions& ions, double const steps = 1.,
                  double const time = 0.) const
    {
        static_assert(GridLayout::dimension == dim);
        constexpr auto dimension = GridLayout::dimension;
        auto const box           = layout.AMRBox();
        auto const dl            = layout.meshSize();

        // local index of the primal node at the lower corner of an AMR cell
        std::array<int, dimension> nodeShift;
        for (std::size_t k = 0; k < dimension; ++k)
            nodeShift[k] = static_cast<int>(layout.physicalStartIndex(QtyCentering::primal,
                                                                      static_cast<Direction>(k)))
                           - box.lower[k];

        auto atParticle = [&](auto const& f, auto const& particle) {
            double out = 0.;
            for (std::uint32_t corner = 0; corner < (1u << dimension); ++corner)
            {
                std::array<std::uint32_t, dimension> idx;
                double w = 1.;
                for (std::size_t k = 0; k < dimension; ++k)
                {
                    bool const up = (corner >> k) & 1u;
                    idx[k] = static_cast<std::uint32_t>(particle.iCell[k] + nodeShift[k] + up);
                    w *= up ? particle.delta[k] : 1. - particle.delta[k];
                }
                out += w * f(idx);
            }
            return out;
        };

        for (auto const& layer : layers)
        {
            if (layer.winds.empty() or layer.direction >= dimension or !layer.reaches(box, dl))
                continue;
            auto const d = layer.direction;

            for (auto& pop : ions)
            {
                MaskWind<dim> const* wind = nullptr;
                for (auto const& w : layer.winds)
                    if (w.population == pop.name())
                        wind = &w;
                if (!wind)
                    continue;

                auto const& n  = pop.particleDensity();
                auto const& Fx = pop.flux()(Component::X);
                auto const& Fy = pop.flux()(Component::Y);
                auto const& Fz = pop.flux()(Component::Z);

                auto const xOf = [&](auto const& particle, std::size_t const k) {
                    return (particle.iCell[k] + particle.delta[k]) * dl[k];
                };
                // the wind at the masked particles, read once, in the order they are visited
                typename FaceProfile<dim>::points_type points;
                for (auto const& particle : pop.domainParticles())
                    if (layer.factor(xOf(particle, d)) < 1.)
                        for (std::size_t k = 0; k < dim; ++k)
                            points[k].push_back(xOf(particle, k));
                if (points[0].empty())
                    continue;
                auto const n0 = wind->density.at(points, time);
                std::array<std::vector<double>, 3> V0;
                for (std::size_t c = 0; c < 3; ++c)
                    V0[c] = wind->velocity[c].at(points, time);

                std::size_t iMasked = 0;
                for (auto& particle : pop.domainParticles())
                {
                    double const f = layer.factor(xOf(particle, d));
                    if (!(f < 1.))
                        continue;
                    auto const i    = iMasked++;
                    double const F  = std::pow(f, steps);
                    double const np = atParticle(n, particle);
                    if (!(np > 0.))
                        continue;
                    std::array<double, 3> const V{atParticle(Fx, particle) / np,
                                                  atParticle(Fy, particle) / np,
                                                  atParticle(Fz, particle) / np};
                    for (std::size_t c = 0; c < 3; ++c)
                        particle.v[c] -= (1. - F) * (V[c] - V0[c][i]);
                    particle.weight *= (n0[i] + F * (np - n0[i])) / np;
                }
            }
        }
    }
};

} // namespace PHARE::core


#endif /* PHARE_CORE_NUMERICS_MASK_LAYER_HPP */
