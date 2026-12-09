// Tests of the outflow particle boundary condition: the face nodes are completed after a deposit.
//
// A 2D patch whose four faces are outflow faces, filled with a uniform plasma in its cells only
// (nothing beyond the faces, as at an outflow face). After the deposit, the nodes whose shape
// crosses a face hold only the inside part of it. The condition divides them by that part, so
// every node of the patch must read the plasma density, for interpolation orders 1, 2 and 3.
// The same for the flux on the E nodes (fluxE, what the time loop deposits): a component that is
// dual along a face normal has other inside parts than the primal nodes.

#include "core/data/particles/particle_array.hpp"
#include "core/numerics/boundary_condition/particle_boundary_condition.hpp"
#include "core/numerics/boundary_condition/particle_boundary_condition_outflow.hpp"
#include "core/numerics/interpolator/interpolator.hpp"

#include "hybrid_bc_test_fixtures.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

using namespace PHARE::core;

namespace
{
template<std::size_t order>
inline constexpr PHARE::SimOpts outflowSimOptions{.dimension = 2, .interp_order = order};
template<std::size_t order>
inline constexpr PHARE::HybridFieldOptions<outflowSimOptions<order>> outflowFieldOptions{};
template<std::size_t order>
using OutflowLayout = GridLayout<PHARE::HybridOptions<outflowFieldOptions<order>>{}>;

template<std::size_t order_>
struct Order
{
    static constexpr std::size_t order = order_;
};

constexpr double density                = 2.;
constexpr std::array<double, 3> bulkVel = {0.7, -0.3, 0.2};
constexpr std::uint32_t perSide         = 20; // particles per cell along each axis
} // namespace


template<typename OrderT>
struct OutflowFaceNodes : testing::Test
{
    static constexpr std::size_t order = OrderT::order;
    using LayoutT                      = OutflowLayout<order>;
    using OutflowT       = ParticleBoundaryConditionOutflow<ParticleArray<2>, Field2D, LayoutT>;
    using data_type      = OutflowT::data_type;

    // 1e-12: order 1 is exact with particles at the middle of equal parts of a cell. Orders 2
    // and 3: the particles sample the shape, a small error is left
    static constexpr double tol = order == 1 ? 1e-12 : 1e-3;

    LayoutT layout{{0.1, 0.1}, {nCellsX2D, nCellsY2D}, {0.0, 0.0}};
    Box<int, 2> const domainBox = layout.AMRBox();

    ParticleArray<2> domain{grow(domainBox, 1)}, patchGhost{grow(domainBox, 1)},
        stock{grow(domainBox, 1)};
    Grid2D rho{"rho", HybridQuantity::Scalar::rho, layout.allocSize(HybridQuantity::Scalar::rho)};
    UsableTensorField<2, 1> F{"F", layout, HybridQuantity::Vector::V};
    // the flux on the E nodes, as the time loop deposits it, with its own density
    Grid2D rhoE{"rhoE", HybridQuantity::Scalar::rho, layout.allocSize(HybridQuantity::Scalar::rho)};
    UsableTensorField<2, 1> FE{"FE", layout, HybridQuantity::Vector::J};

    OutflowT outflow;

    OutflowFaceNodes()
    {
        rho.zero();
        rhoE.zero();
        for (std::size_t c = 0; c < 3; ++c)
        {
            F[c].zero();
            FE[c].zero();
        }

        // uniform plasma in the cells of the patch only
        double const weight = density / (perSide * perSide);
        for (int i = domainBox.lower[0]; i <= domainBox.upper[0]; ++i)
            for (int j = domainBox.lower[1]; j <= domainBox.upper[1]; ++j)
                for (std::uint32_t a = 0; a < perSide; ++a)
                    for (std::uint32_t b = 0; b < perSide; ++b)
                        domain.push_back(Particle<2>{weight,
                                                     {i, j},
                                                     {(a + 0.5) / perSide, (b + 0.5) / perSide},
                                                     bulkVel});

        Interpolator<2, order> interpolate;
        interpolate(domain, rho, F, layout);
        interpolate.depositDensityAndFluxE(domain, rhoE, FE, layout);
    }

    void apply(BoundaryLocation const location, Box<int, 2> const& box,
               ParticleBoundaryStage const stage = ParticleBoundaryStage::Moments)
    {
        data_type data{domain, patchGhost, stock, *(&rho), F};
        outflow.apply(stage, data, location, box, layout, 0.);
        data_type dataE{domain, patchGhost, stock, *(&rhoE), FE};
        outflow.apply(stage, dataE, location, box, layout, 0.);
    }

    // the face boxes and the corner boxes of the patch, ghost width 1, as SAMRAI gives them
    // (a face box also covers the cells in front of the neighbours along the face)
    void applyAllFacesAndCorners(ParticleBoundaryStage const stage = ParticleBoundaryStage::Moments)
    {
        auto const lo = domainBox.lower, up = domainBox.upper;
        apply(BoundaryLocation::XLower, {{lo[0] - 1, lo[1] - 1}, {lo[0] - 1, up[1] + 1}}, stage);
        apply(BoundaryLocation::XUpper, {{up[0] + 1, lo[1] - 1}, {up[0] + 1, up[1] + 1}}, stage);
        apply(BoundaryLocation::YLower, {{lo[0] - 1, lo[1] - 1}, {up[0] + 1, lo[1] - 1}}, stage);
        apply(BoundaryLocation::YUpper, {{lo[0] - 1, up[1] + 1}, {up[0] + 1, up[1] + 1}}, stage);
        for (auto const& corner : cornerBoxes())
            apply(BoundaryLocation::XLower, corner, stage); // master location: any
    }

    // the Ohm-moment ghost fill of the four faces and the corners, on rhoE and FE
    void fillOhmMomentGhostsAllFacesAndCorners()
    {
        auto const lo = domainBox.lower, up = domainBox.upper;
        auto const fill = [&](BoundaryLocation const location, Box<int, 2> const& box) {
            outflow.fillOhmMomentGhosts(*rhoE, FE, location, box, layout);
        };
        fill(BoundaryLocation::XLower, {{lo[0] - 1, lo[1] - 1}, {lo[0] - 1, up[1] + 1}});
        fill(BoundaryLocation::XUpper, {{up[0] + 1, lo[1] - 1}, {up[0] + 1, up[1] + 1}});
        fill(BoundaryLocation::YLower, {{lo[0] - 1, lo[1] - 1}, {up[0] + 1, lo[1] - 1}});
        fill(BoundaryLocation::YUpper, {{lo[0] - 1, up[1] + 1}, {up[0] + 1, up[1] + 1}});
        for (auto const& corner : cornerBoxes())
            fill(BoundaryLocation::XLower, corner);
    }

    std::array<Box<int, 2>, 4> cornerBoxes() const
    {
        auto const lo = domainBox.lower, up = domainBox.upper;
        return {Box<int, 2>{{lo[0] - 1, lo[1] - 1}, {lo[0] - 1, lo[1] - 1}},
                Box<int, 2>{{up[0] + 1, lo[1] - 1}, {up[0] + 1, lo[1] - 1}},
                Box<int, 2>{{lo[0] - 1, up[1] + 1}, {lo[0] - 1, up[1] + 1}},
                Box<int, 2>{{up[0] + 1, up[1] + 1}, {up[0] + 1, up[1] + 1}}};
    }

    // local index of the k-th physical node from the lower (or upper) face along d
    std::uint32_t node(std::size_t d, std::size_t k, bool lower = true) const
    {
        auto const dir = static_cast<Direction>(d);
        return lower ? layout.physicalStartIndex(QtyCentering::primal, dir) + k
                     : layout.physicalEndIndex(QtyCentering::primal, dir) - k;
    }

    template<typename Fn>
    void forEachPhysicalNode(Fn&& fn) const
    {
        for (auto i = node(0, 0); i <= node(0, 0, false); ++i)
            for (auto j = node(1, 0); j <= node(1, 0, false); ++j)
                fn(i, j);
    }
};

using Orders = testing::Types<Order<1>, Order<2>, Order<3>>;
TYPED_TEST_SUITE(OutflowFaceNodes, Orders);


TYPED_TEST(OutflowFaceNodes, theDepositAloneLeavesTheFaceNodesShort)
{
    // the face node has half its shape inside, the corner node a quarter
    auto const y = this->node(1, 3); // far from the y faces
    EXPECT_NEAR(density / 2., this->rho(this->node(0, 0), y), this->tol * density);
    EXPECT_NEAR(density / 4., this->rho(this->node(0, 0), this->node(1, 0)), this->tol * density);
    if constexpr (TestFixture::order == 2)
        EXPECT_NEAR(density * 47. / 48., this->rho(this->node(0, 1), y), this->tol * density);
    if constexpr (TestFixture::order == 3)
        EXPECT_NEAR(density * 23. / 24., this->rho(this->node(0, 1), y), this->tol * density);
}


TYPED_TEST(OutflowFaceNodes, everyNodeReadsTheDensityAndTheFluxAfterTheFourFaces)
{
    this->applyAllFacesAndCorners();

    this->forEachPhysicalNode([&](auto i, auto j) {
        EXPECT_NEAR(density, this->rho(i, j), this->tol * density) << "node " << i << "," << j;
        for (std::size_t c = 0; c < 3; ++c)
            EXPECT_NEAR(density * bulkVel[c], this->F[c](i, j), this->tol * density)
                << "F" << c << " node " << i << "," << j;
    });
}


TYPED_TEST(OutflowFaceNodes, everyNodeOfTheFluxOnTheENodesReadsTheFluxAfterTheFourFaces)
{
    // before: the first node of F_x from an x face (dual, half a cell inside) is short
    auto const& layout = this->layout;
    auto const yMid    = layout.physicalStartIndex(QtyCentering::primal, Direction::Y) + 3;
    auto const xDual0  = layout.physicalStartIndex(QtyCentering::dual, Direction::X);
    using O            = typename TestFixture::OutflowT;
    EXPECT_NEAR(density * bulkVel[0] * O::insideFraction(0, QtyCentering::dual),
                this->FE[0](xDual0, yMid), this->tol * density);

    this->applyAllFacesAndCorners();

    for (std::size_t c = 0; c < 3; ++c)
    {
        auto const& Fc = this->FE[c];
        auto const [x0, x1] = layout.physicalStartToEnd(Fc, Direction::X);
        auto const [y0, y1] = layout.physicalStartToEnd(Fc, Direction::Y);
        for (auto i = x0; i <= x1; ++i)
            for (auto j = y0; j <= y1; ++j)
                EXPECT_NEAR(density * bulkVel[c], Fc(i, j), this->tol * density)
                    << "FE" << c << " node " << i << "," << j;
    }
    this->forEachPhysicalNode([&](auto i, auto j) {
        EXPECT_NEAR(density, this->rhoE(i, j), this->tol * density) << "node " << i << "," << j;
    });
}


// Ohm reads n and chargeFluxE one node beyond the patch (upstream #1610): after the four faces
// mirror them, every node of the arrays, ghosts and corners included, reads the uniform plasma
TYPED_TEST(OutflowFaceNodes, theOhmMomentGhostsReadTheUniformPlasmaAfterTheMirror)
{
    this->applyAllFacesAndCorners();
    this->fillOhmMomentGhostsAllFacesAndCorners();

    auto const checkAll = [&](auto const& field, double const expected, std::string const& name) {
        auto const shape = field.shape();
        for (std::uint32_t i = 0; i < shape[0]; ++i)
            for (std::uint32_t j = 0; j < shape[1]; ++j)
                EXPECT_NEAR(expected, field(i, j), this->tol * density)
                    << name << " node " << i << "," << j;
    };
    checkAll(this->rhoE, density, "n");
    for (std::size_t c = 0; c < 3; ++c)
        checkAll(this->FE[c], density * bulkVel[c], "FE" + std::to_string(c));
}


// the mirror itself, on values that differ at every node: x-lower face only
TYPED_TEST(OutflowFaceNodes, theMirrorCopiesNodeKInsideToNodeKOutside)
{
    auto& layout = this->layout;
    auto fill    = [](auto& field) {
        auto const shape = field.shape();
        for (std::uint32_t i = 0; i < shape[0]; ++i)
            for (std::uint32_t j = 0; j < shape[1]; ++j)
                field(i, j) = 100. * i + j;
    };
    fill(this->rhoE);
    for (std::size_t c = 0; c < 3; ++c)
        fill(this->FE[c]);
    auto const before = this->rhoE;
    auto const beforeFx = this->FE[0];

    auto const lo = this->domainBox.lower, up = this->domainBox.upper;
    Box<int, 2> const xLowerFace{{lo[0] - 1, lo[1] - 1}, {lo[0] - 1, up[1] + 1}};
    this->outflow.fillOhmMomentGhosts(*this->rhoE, this->FE, BoundaryLocation::XLower, xLowerFace,
                                      layout);

    auto const ny = this->rhoE.shape()[1];
    // n, primal: node face - k = node face + k, the face node and the inside untouched
    auto const face   = layout.physicalStartIndex(QtyCentering::primal, Direction::X);
    auto const ghost0 = layout.ghostStartIndex(QtyCentering::primal, Direction::X);
    for (std::uint32_t j = 0; j < ny; ++j)
    {
        for (std::uint32_t k = 1; k <= face - ghost0; ++k)
            EXPECT_EQ(before(face + k, j), this->rhoE(face - k, j)) << "k " << k << " j " << j;
        EXPECT_EQ(before(face, j), this->rhoE(face, j));
    }
    // F_x, dual along x: node face - 1/2 - k = node face + 1/2 + k
    auto const first   = layout.physicalStartIndex(QtyCentering::dual, Direction::X);
    auto const ghost0d = layout.ghostStartIndex(QtyCentering::dual, Direction::X);
    for (std::uint32_t j = 0; j < this->FE[0].shape()[1]; ++j)
        for (std::uint32_t k = 0; k < first - ghost0d; ++k)
            EXPECT_EQ(beforeFx(first + k, j), this->FE[0](first - 1 - k, j))
                << "k " << k << " j " << j;
    // nothing changes beyond the other faces
    auto const upper = layout.physicalEndIndex(QtyCentering::primal, Direction::X);
    EXPECT_EQ(before(upper + 1, 3), this->rhoE(upper + 1, 3));
}


TYPED_TEST(OutflowFaceNodes, predictedMomentsCompletesTheSameWay)
{
    this->applyAllFacesAndCorners(ParticleBoundaryStage::PredictedMoments);

    this->forEachPhysicalNode([&](auto i, auto j) {
        EXPECT_NEAR(density, this->rho(i, j), this->tol * density) << "node " << i << "," << j;
    });
}


TYPED_TEST(OutflowFaceNodes, cornerBoxesAndOtherStagesChangeNothing)
{
    auto const before = this->rho;

    for (auto const& corner : this->cornerBoxes())
        this->apply(BoundaryLocation::XLower, corner);

    auto const lo = this->domainBox.lower, up = this->domainBox.upper;
    Box<int, 2> const xLowerFace{{lo[0] - 1, lo[1] - 1}, {lo[0] - 1, up[1] + 1}};
    for (auto const stage : {ParticleBoundaryStage::Init, ParticleBoundaryStage::PredictedRefill,
                             ParticleBoundaryStage::Refill, ParticleBoundaryStage::Leavers})
        this->apply(BoundaryLocation::XLower, xLowerFace, stage);

    this->forEachPhysicalNode(
        [&](auto i, auto j) { EXPECT_EQ(before(i, j), this->rho(i, j)) << i << "," << j; });
    EXPECT_EQ(this->domain.size(), nCellsX2D * nCellsY2D * perSide * perSide);
}


TYPED_TEST(OutflowFaceNodes, oneFaceScalesOnlyItsOwnNodes)
{
    auto const before = this->rho;
    auto const lo = this->domainBox.lower, up = this->domainBox.upper;
    this->apply(BoundaryLocation::XUpper, {{up[0] + 1, lo[1] - 1}, {up[0] + 1, up[1] + 1}});

    auto const y = this->node(1, 3);
    EXPECT_NEAR(density, this->rho(this->node(0, 0, false), y), this->tol * density);
    // the x-lower face node is untouched: still half
    EXPECT_EQ(before(this->node(0, 0), y), this->rho(this->node(0, 0), y));
    // a node far from the face is untouched
    EXPECT_EQ(before(this->node(0, 4), y), this->rho(this->node(0, 4), y));
}


TEST(OutflowInsideFraction, isTheInsidePartOfTheBSplineShape)
{
    using O1 = ParticleBoundaryConditionOutflow<ParticleArray<2>, Field2D, OutflowLayout<1>>;
    using O2 = ParticleBoundaryConditionOutflow<ParticleArray<2>, Field2D, OutflowLayout<2>>;
    using O3 = ParticleBoundaryConditionOutflow<ParticleArray<2>, Field2D, OutflowLayout<3>>;

    EXPECT_EQ(0.5, O1::insideFraction(0));
    EXPECT_EQ(1.0, O1::insideFraction(1));
    EXPECT_EQ(0.5, O2::insideFraction(0));
    EXPECT_EQ(47. / 48., O2::insideFraction(1));
    EXPECT_EQ(1.0, O2::insideFraction(2));
    EXPECT_EQ(0.5, O3::insideFraction(0));
    EXPECT_EQ(23. / 24., O3::insideFraction(1));
    EXPECT_EQ(1.0, O3::insideFraction(2));
    // dual along the normal: node k at face + k + 1/2
    auto constexpr dual = QtyCentering::dual;
    EXPECT_EQ(7. / 8., O1::insideFraction(0, dual));
    EXPECT_EQ(1.0, O1::insideFraction(1, dual));
    EXPECT_EQ(5. / 6., O2::insideFraction(0, dual));
    EXPECT_EQ(1.0, O2::insideFraction(1, dual));
    EXPECT_EQ(307. / 384., O3::insideFraction(0, dual));
    EXPECT_EQ(383. / 384., O3::insideFraction(1, dual));
    EXPECT_EQ(1.0, O3::insideFraction(2, dual));
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
