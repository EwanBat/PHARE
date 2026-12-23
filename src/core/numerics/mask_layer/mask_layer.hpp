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
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>


namespace PHARE::core
{
/**
 * @brief A mask layer next to a hybrid inflow face: B = B0 + B1, with B0 the field of the wind
 * (the face's B). After each step, in the layer, the tangential components of B1 are multiplied
 * by F < 1; B0 is never touched (Li, Fu & Dorfman 2022, ApJ 924 33,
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
 * level is masked at the same rate per unit time (a level-1 step is a quarter of a level-0 step).
 *
 * div B: masking B_t alone would add (F - 1) d_t B1_t to div B at every step, and Faraday never
 * removes it (up to 29 % of B0/dx in the Daughton runs, 2026-12-18). So in 2D the in-plane B_t, and
 * in 3D both B_t, are masked as the curl of a potential (curlContribute, curlApply), which changes
 * B_n too and keeps the discrete div B to round-off. 1D: B_y, B_z directly (div B does not see
 * them). 2D: B_z directly.
 *
 * Known limit: a wave that varies along the face leaves a B_n on the face, which E = -V x B,
 * imposed there, cannot remove. One Alfven packet (inflow_mask_wave_2d.py, 2026-12-22): up to 85 %
 * of the largest B_y of the wave in the layer, then it fades with the wave, without growth over
 * 18000 steps. Not measured with waves that never stop.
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
     *  refilled by the caller), the patch alone (no level table: unit tests, 1D). Layers of two
     *  faces multiply at a corner. A patch far from every layer is left untouched. @p steps: the
     *  exponent of F (see steps()); @p time: the time B0 is read at. */
    template<typename GridLayout, typename VecField>
    void operator()(GridLayout const& layout, VecField& B, double const steps = 1.,
                    double const time = 0.) const
    {
        static_assert(GridLayout::dimension == dim);
        auto const box = layout.AMRBox();
        auto const dl  = layout.meshSize();

        for (auto const& layer : layers)
        {
            if (layer.direction >= dim)
                throw std::runtime_error("MaskLayer: a layer along direction "
                                         + std::to_string(layer.direction) + " in a "
                                         + std::to_string(dim) + "D simulation");
            if (!layer.reaches(box, dl))
                continue;
            maskDirect(layer, layout, B, steps, time);
            if constexpr (dim > 1)
                curlMask_(layer, layout, B, steps, time);
        }
    }


    /** @brief the tangential components that are not directions of the run (B_y, B_z in 1D, B_z in
     *  2D, none in 3D): masked directly, since div B does not see them */
    template<typename GridLayout, typename VecField>
    static void maskDirect(MaskLayer<dim> const& layer, GridLayout const& layout, VecField& B,
                           double const steps, double const time)
    {
        auto const d = layer.direction;
        for (auto const c : {Component::X, Component::Y, Component::Z})
        {
            auto const ic = static_cast<std::size_t>(c);
            if (ic == d or ic < dim)
                continue; // B_n, and the tangential B of the run's directions: the curl part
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


    /** @brief The curl part, 2D and 3D. Normal d, and each tangential direction s of the run
     *  (s != d, s < dim): the mask wants dB_s = (F - 1)(B_s - B0_s) on the B_s nodes (primal s,
     *  dual elsewhere). With Phi_s the running sum of dl_d dB_s along d from the inner edge
     *  (Phi_s = 0 there):
     *
     *      B_s += d_d Phi_s   (= dB_s: the old mask exactly)       B_n -= sum_s d_s Phi_s
     *
     *  = the curl of A = (A_s1, A_s2) = (Phi_s2, -Phi_s1), A_n = 0. On the Yee mesh
     *  div B changes by sum_s d_s d_d Phi_s - d_d sum_s d_s Phi_s = 0, term by term.
     *
     *  The table holds, per s, [row = tangential index: node along s, cell along the other
     *  tangential direction][layer cell along d]: the sum of dl_d dB_s over the patches that hold
     *  that node (buf), and how many patches do (count). Every patch writes every node it holds;
     *  buf is summed over the ranks at each step (the solver: mpi::sumInPlace), count comes once
     *  from the boxes of the level (levelTable); Phi uses sum / count. A node held by
     *  two patches gets (a + a) / 2 = a exactly, and every patch sums the same column in the same
     *  order: the two copies of a patch-border node get the same bits (PHARE never resyncs them).
     *  The count also tells which layer cells a level covers (checkCoverage). */
    struct CurlTable
    {
        std::size_t d = 0;
        std::array<int, dim> lo{}, up{};   //!< cells along each direction (AMR indices)
        std::array<bool, dim> periodic{};  //!< node up + 1 is node lo along a periodic direction
        int k0 = 0, nC = 0;                //!< layer cells along d: k0 .. k0 + nC - 1
        std::vector<std::size_t> comps{};  //!< the tangential directions s of the run
        std::vector<std::size_t> offset{}; //!< where comp i starts in buf and count
        std::vector<double> buf{};         //!< the sums, one array for the sum over the ranks
        std::vector<int> count{};          //!< the patches that hold each node of buf

        int cells(std::size_t k) const { return up[k] - lo[k] + 1; }
        //! extent of the row index along k for comp s: nodes along s, cells elsewhere
        int ext(std::size_t s, std::size_t k) const
        {
            return cells(k) + (k == s and !periodic[k] ? 1 : 0);
        }
        std::size_t nRows(std::size_t s) const
        {
            std::size_t n = 1;
            for (std::size_t k = 0; k < dim; ++k)
                if (k != d)
                    n *= static_cast<std::size_t>(ext(s, k));
            return n;
        }
        //! row of the AMR indices @p g (g[d] ignored): node along s, cell along the others
        std::size_t row(std::size_t s, std::array<int, dim> const& g) const
        {
            std::size_t r = 0;
            for (std::size_t k = 0; k < dim; ++k)
                if (k != d)
                {
                    int i = g[k] - lo[k];
                    if (periodic[k])
                        i = (i % cells(k) + cells(k)) % cells(k);
                    r = r * static_cast<std::size_t>(ext(s, k)) + static_cast<std::size_t>(i);
                }
            return r;
        }
        std::size_t sumAt(std::size_t ic, std::size_t r, int k) const
        {
            return offset[ic] + r * static_cast<std::size_t>(nC) + static_cast<std::size_t>(k - k0);
        }
        double value(std::size_t ic, std::size_t r, int k) const
        {
            auto const at = sumAt(ic, r, k);
            return count[at] > 0 ? buf[at] / count[at] : 0.;
        }
    };

    //! the layer cells along d on the domain side of the face (AMR indices), [first, last]
    static std::array<int, 2> layerCells(MaskLayer<dim> const& layer, double const dlNormal)
    {
        int const f = static_cast<int>(std::lround(layer.face / dlNormal));
        int const n = static_cast<int>(std::ceil(layer.thickness / dlNormal)) + 1;
        int first = std::numeric_limits<int>::max(), last = std::numeric_limits<int>::min();
        for (int k = layer.lower ? f : f - n; k < (layer.lower ? f + n : f); ++k)
        {
            double const x    = (k + 0.5) * dlNormal;
            bool const inside = layer.lower ? x > layer.face : x < layer.face;
            if (inside and layer.factor(x) < 1.)
            {
                first = std::min(first, k);
                last  = std::max(last, k);
            }
        }
        return {first, last};
    }

    /** @brief an empty table for @p layer over the cells [lo, up] of a level (or of one patch),
     *  @p dlNormal its mesh size along the normal, @p periodic along each direction */
    static CurlTable curlTable(MaskLayer<dim> const& layer, std::array<int, dim> const& lo,
                               std::array<int, dim> const& up, double const dlNormal,
                               std::array<bool, dim> const& periodic)
    {
        CurlTable table{layer.direction, lo, up, periodic};
        auto const [first, last] = layerCells(layer, dlNormal);
        table.k0                 = first;
        table.nC                 = std::max(0, last - first + 1);
        for (std::size_t s = 0; s < dim; ++s)
            if (s != table.d)
            {
                table.offset.push_back(table.buf.size());
                table.comps.push_back(s);
                table.buf.resize(table.buf.size()
                                 + table.nRows(s) * static_cast<std::size_t>(table.nC));
            }
        table.count.resize(table.buf.size());
        return table;
    }

    /** @brief the table of @p layer for a level made of the patches @p boxes (all ranks'), counts
     *  included: over the part of the domain [lo, up] that the patches in the layer cover, so a
     *  small refined level sums a small table. Empty if no patch reaches the layer. */
    static CurlTable levelTable(MaskLayer<dim> const& layer, std::array<int, dim> const& lo,
                                std::array<int, dim> const& up, double const dlNormal,
                                std::array<bool, dim> periodic,
                                std::vector<Box<int, dim>> const& boxes)
    {
        auto const d             = layer.direction;
        auto const [first, last] = layerCells(layer, dlNormal);
        auto from = up, to = lo;
        bool reached = false;
        for (auto const& box : boxes)
            if (box.upper[d] >= first and box.lower[d] <= last)
            {
                reached = true;
                for (std::size_t k = 0; k < dim; ++k)
                {
                    from[k] = std::min(from[k], box.lower[k]);
                    to[k]   = std::max(to[k], box.upper[k]);
                }
            }
        if (!reached)
            return CurlTable{d};
        for (std::size_t k = 0; k < dim; ++k) // the end node is the first one on a full turn only
            periodic[k] = periodic[k] and from[k] == lo[k] and to[k] == up[k];

        auto table = curlTable(layer, from, to, dlNormal, periodic);
        for (auto const& box : boxes)
            curlCount(box, table);
        return table;
    }

    //! the B_s nodes of @p table that the patch @p box holds, per s: f(ic, s, from, to)
    template<typename F>
    static void forEachPatchNodes_(Box<int, dim> const& box, CurlTable const& table, F&& f)
    {
        for (std::size_t ic = 0; ic < table.comps.size(); ++ic)
        {
            auto const s = table.comps[ic];
            std::array<int, dim> from, to;
            for (std::size_t k = 0; k < dim; ++k)
            {
                from[k] = box.lower[k];
                to[k]   = box.upper[k] + (k == s ? 1 : 0); // nodes along s
            }
            from[table.d] = std::max(box.lower[table.d], table.k0);
            to[table.d]   = std::min(box.upper[table.d], table.k0 + table.nC - 1);
            f(ic, s, from, to);
        }
    }

    //! adds the patch @p box to the counts of @p table
    static void curlCount(Box<int, dim> const& box, CurlTable& table)
    {
        forEachPatchNodes_(box, table, [&](auto ic, auto s, auto const& from, auto const& to) {
            forEachIndex_(from, to, [&](auto const& g) {
                table.count[table.sumAt(ic, table.row(s, g), g[table.d])] += 1;
            });
        });
    }

    /** @brief adds dl_d dB_s of every layer B_s node this patch holds, for each tangential
     *  direction s. dB_s = (F^steps - 1)(B_s - B0_s), B0 read at @p time. */
    template<typename GridLayout, typename VecField>
    static void curlContribute(MaskLayer<dim> const& layer, GridLayout const& layout,
                               VecField const& B, double const steps, double const time,
                               CurlTable& table)
    {
        auto const d   = layer.direction;
        auto const box = layout.AMRBox();
        auto const dl  = layout.meshSize();
        if (table.nC == 0)
            return;
        std::vector<double> Fs; // F^steps of each layer cell: it depends on g[d] only
        for (int k = table.k0; k < table.k0 + table.nC; ++k)
            Fs.push_back(std::pow(layer.factor((k + 0.5) * dl[d]), steps));

        forEachPatchNodes_(box, table, [&](auto ic, auto s, auto const& from, auto const& to) {
            auto const& Bs = B(static_cast<Component>(s));
            std::vector<std::array<int, dim>> nodes;
            forEachIndex_(from, to, [&](auto const& g) { nodes.push_back(g); });
            if (nodes.empty())
                return;

            auto const position = [&](std::array<int, dim> const& g, std::size_t k) {
                return (g[k] + (k == s ? 0. : 0.5)) * dl[k];
            };
            auto const& b0 = layer.B0[s];
            std::vector<double> b0s(nodes.size(), b0.isUniform() ? b0.uniformValue() : 0.);
            if (!b0.isUniform())
            {
                typename FaceProfile<dim>::points_type points;
                for (auto const& g : nodes)
                    for (std::size_t k = 0; k < dim; ++k)
                        points[k].push_back(position(g, k));
                b0s = b0.at(points, time);
            }
            for (std::size_t i = 0; i < nodes.size(); ++i)
            {
                auto const& g  = nodes[i];
                double const b = element_(Bs, localIndex_(layout, g, s));
                double const F = Fs[static_cast<std::size_t>(g[d] - table.k0)];
                double const z = b0s[i];
                table.buf[table.sumAt(ic, table.row(s, g), g[d])]
                    += dl[d] * ((z + F * (b - z)) - b);
            }
        });
    }

    /** @brief refuses a table where a row is covered on part of the layer only: a level (or a
     *  patch, in the one-patch path) that cuts the layer along its normal would pin Phi = 0 at
     *  its own end instead of the inner edge. Every rank holds the same counts, so every rank
     *  throws together. */
    static void checkCoverage(MaskLayer<dim> const& layer, CurlTable const& table,
                              std::string const& where)
    {
        for (std::size_t ic = 0; ic < table.comps.size(); ++ic)
            for (std::size_t r = 0; r < table.nRows(table.comps[ic]); ++r)
            {
                bool some = false, all = true;
                for (int k = table.k0; k < table.k0 + table.nC; ++k)
                {
                    bool const covered = table.count[table.sumAt(ic, r, k)] > 0;
                    some               = some or covered;
                    all                = all and covered;
                }
                if (some and !all)
                    throw std::runtime_error(
                        "MaskLayer: " + where
                        + " covers only part of the mask layer along its "
                          "normal (face "
                        + std::to_string(layer.face) + ", direction "
                        + std::to_string(layer.direction) + ", thickness "
                        + std::to_string(layer.thickness)
                        + "): a level that reaches the layer must hold it from the face to the "
                          "inner edge (larger patches, other refinement boxes, or a thinner "
                          "layer)");
            }
    }

    /** @brief Phi_s from the summed @p table, then on this patch's domain nodes
     *  B_s += d_d Phi_s and B_n -= d_s Phi_s, for each tangential direction s. */
    template<typename GridLayout, typename VecField>
    static void curlApply(MaskLayer<dim> const& layer, GridLayout const& layout, VecField& B,
                          CurlTable const& table)
    {
        if (table.nC == 0)
            return;
        auto const d   = layer.direction;
        auto const box = layout.AMRBox();
        auto const dl  = layout.meshSize();
        int const kEnd = table.k0 + table.nC; // one past the last layer cell
        if (layer.lower ? box.lower[d] >= kEnd : box.upper[d] + 1 <= table.k0)
            return; // the patch is beyond the inner edge: Phi = 0 on all its nodes
        auto& Bn     = B(static_cast<Component>(d));
        int const nJ = box.upper[d] - box.lower[d] + 2; // primal d nodes of the patch

        // Phi at the primal d nodes of the patch for table row r: the running sum from the inner
        // edge, in the same order on every patch
        auto phiColumn = [&](std::size_t ic, std::size_t r, double* col) {
            std::fill(col, col + nJ, 0.);
            double acc = 0.;
            if (layer.lower) // inner edge at kEnd: Phi(j) = -sum_{k = j}^{kEnd - 1}
            {
                for (int k = kEnd - 1; k >= table.k0; --k)
                {
                    acc -= table.value(ic, r, k);
                    int const j = k - box.lower[d];
                    if (j >= 0 and j < nJ)
                        col[j] = acc;
                }
                for (int j = 0; j < nJ and box.lower[d] + j < table.k0; ++j)
                    col[j] = acc; // between the face and k0: the whole layer
            }
            else // inner edge at k0: Phi(j) = sum_{k = k0}^{j - 1}
            {
                for (int k = table.k0; k < kEnd; ++k)
                {
                    acc += table.value(ic, r, k);
                    int const j = k + 1 - box.lower[d];
                    if (j >= 0 and j < nJ)
                        col[j] = acc;
                }
                for (int j = nJ - 1; j >= 0 and box.lower[d] + j > kEnd; --j)
                    col[j] = acc;
            }
        };

        for (std::size_t ic = 0; ic < table.comps.size(); ++ic)
        {
            auto const s = table.comps[ic];
            auto& Bs     = B(static_cast<Component>(s));

            // the tangential indices of the patch for comp s: nodes along s, cells elsewhere
            std::array<int, dim> from, to;
            for (std::size_t k = 0; k < dim; ++k)
            {
                from[k] = box.lower[k];
                to[k]   = box.upper[k] + (k == s ? 1 : 0);
            }
            from[d] = to[d] = box.lower[d]; // one entry along d: the column
            std::vector<std::array<int, dim>> rows;
            forEachIndex_(from, to, [&](auto const& g) { rows.push_back(g); });

            std::vector<double> phi(rows.size() * static_cast<std::size_t>(nJ));
            for (std::size_t i = 0; i < rows.size(); ++i)
                phiColumn(ic, table.row(s, rows[i]), phi.data() + i * nJ);

            // B_s += d_d Phi_s on the B_s nodes (primal s, dual d)
            for (std::size_t i = 0; i < rows.size(); ++i)
                for (int c = 0; c < nJ - 1; ++c)
                {
                    auto g = rows[i];
                    g[d]   = box.lower[d] + c;
                    element_(Bs, localIndex_(layout, g, s))
                        += (phi[i * nJ + c + 1] - phi[i * nJ + c]) / dl[d];
                }
            // B_n -= d_s Phi_s on the B_n nodes (dual s, primal d): rows i and i + stride along s
            std::size_t stride = 1; // rows are ordered with the last direction fastest
            for (std::size_t k = s + 1; k < dim; ++k)
                if (k != d)
                    stride *= static_cast<std::size_t>(to[k] - from[k] + 1);
            for (std::size_t i = 0; i < rows.size(); ++i)
            {
                if (rows[i][s] == to[s]) // the last node along s: no cell beyond it
                    continue;
                for (int j = 0; j < nJ; ++j)
                {
                    auto g = rows[i];
                    g[d]   = box.lower[d] + j;
                    element_(Bn, localIndex_(layout, g, d))
                        -= (phi[(i + stride) * nJ + j] - phi[i * nJ + j]) / dl[s];
                }
            }
        }
    }

    /** @brief the curl part on one patch alone (its own table, no sum): the patch must hold the
     *  whole layer along d (refused otherwise, checkCoverage). The unit tests use it. */
    template<typename GridLayout, typename VecField>
    static void curlMask_(MaskLayer<dim> const& layer, GridLayout const& layout, VecField& B,
                          double const steps, double const time)
    {
        auto const box = layout.AMRBox();
        std::array<int, dim> lo, up;
        for (std::size_t k = 0; k < dim; ++k)
        {
            lo[k] = box.lower[k];
            up[k] = box.upper[k];
        }
        auto table = curlTable(layer, lo, up, layout.meshSize()[layer.direction], {});
        curlCount(box, table);
        checkCoverage(layer, table, "a patch");
        curlContribute(layer, layout, B, steps, time, table);
        curlApply(layer, layout, B, table);
    }

private:
    // calls f(g) for every g in the box [from, to] (inclusive), last direction fastest
    template<typename F>
    static void forEachIndex_(std::array<int, dim> const& from, std::array<int, dim> const& to,
                              F&& f)
    {
        for (std::size_t k = 0; k < dim; ++k)
            if (from[k] > to[k])
                return;
        auto g = from;
        while (true)
        {
            f(g);
            std::size_t k = dim;
            while (true)
            {
                --k;
                if (++g[k] <= to[k])
                    break;
                g[k] = from[k];
                if (k == 0)
                    return;
            }
        }
    }

    // local index of the B node at AMR indices g (g[k] a node along k for k == primal, a cell
    // elsewhere) of component c: B_c is primal along c, dual elsewhere
    template<typename GridLayout>
    static std::array<std::uint32_t, dim>
    localIndex_(GridLayout const& layout, std::array<int, dim> const& g, std::size_t const c)
    {
        auto const box = layout.AMRBox();
        std::array<std::uint32_t, dim> idx;
        for (std::size_t k = 0; k < dim; ++k)
        {
            auto const centering = k == c ? QtyCentering::primal : QtyCentering::dual;
            idx[k]               = static_cast<std::uint32_t>(
                layout.physicalStartIndex(centering, static_cast<Direction>(k)) + g[k]
                - box.lower[k]);
        }
        return idx;
    }

    template<typename Field>
    static auto& element_(Field& f, std::array<std::uint32_t, dim> const& i)
    {
        if constexpr (dim == 1)
            return f(i[0]);
        else if constexpr (dim == 2)
            return f(i[0], i[1]);
        else
            return f(i[0], i[1], i[2]);
    }

public:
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
                // (a uniform wind: one value for all)
                bool const uniform = wind->density.isUniform() and areUniform(wind->velocity);
                typename FaceProfile<dim>::points_type points;
                if (uniform)
                    for (auto& x : points)
                        x.push_back(0.);
                else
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
                    auto const i    = uniform ? 0 : iMasked++;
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
