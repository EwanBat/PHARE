// Mask layer of a hybrid inflow face: B_t <- B0_t + F (B_t - B0_t) near the face, normal B
// untouched (core/numerics/mask_layer/mask_layer.hpp).

#include "phare_core.hpp"
#include "simulator/simulator_def.hpp"

#include "core/numerics/mask_layer/mask_layer.hpp"

#include "tests/core/data/vecfield/test_vecfield_fixtures.hpp"
#include "tests/core/data/ion_population/test_ion_population_fixtures.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace PHARE::core;

namespace
{
template<std::size_t dim>
using Layout_t = PHARE::core::PHARE_Types<PHARE::SimOpts{dim, 1}>::Hybrid::GridLayout_t;

// 1D: dx 0.1, 50 cells, [0, 5]; 2D: dx 0.1 x 0.2, 50 x 40 cells, [0, 5] x [0, 8]
template<std::size_t dim>
Layout_t<dim> makeLayout()
{
    if constexpr (dim == 1)
        return {{{0.1}}, {{50}}, {0.}};
    else if constexpr (dim == 2)
        return {{{0.1, 0.2}}, {{50, 40}}, {0., 0.}};
    else
        return {{{0.1, 0.2, 0.25}}, {{24, 16, 12}}, {0., 0., 0.}};
}

constexpr std::array<double, 3> B0{1.0, 0.2, -0.3};

template<std::size_t dim = 1>
MaskLayer<dim> lowerX(double strength = 0.01)
{
    return {0, true, 0.0, 1.0, strength, uniformProfiles<dim>(B0)}; // face x = 0, 10 cells thick
}

template<std::size_t dim = 1>
MaskLayer<dim> upperX(double strength = 0.01)
{
    return {0, false, 5.0, 1.0, strength, uniformProfiles<dim>(B0)}; // face x = 5
}

// B1 of component c at x: a wave plus a constant, never 0 in the box
double b1(std::size_t c, double x)
{
    return 0.1 * (1. + static_cast<double>(c)) + 0.05 * std::sin(3. * x);
}

template<std::size_t dim>
struct Fixture
{
    Layout_t<dim> layout = makeLayout<dim>();
    UsableVecField<dim> B{"B", layout, HybridQuantity::Vector::B};
    UsableVecField<dim> Bref{"Bref", layout, HybridQuantity::Vector::B};

    Fixture()
    {
        for (auto const c : {Component::X, Component::Y, Component::Z})
        {
            auto const ic = static_cast<std::size_t>(c);
            for (auto* f : {&B, &Bref})
            {
                auto& Bc = (*f)(c);
                layout.evalOnGhostBox(Bc, [&](auto const&... ijk) {
                    auto const x = layout.fieldNodeCoordinates(
                        Bc, layout.localToAMR(Point{ijk...}.as_signed()));
                    Bc(ijk...) = B0[ic] + b1(ic, x[0]);
                });
            }
        }
    }

    // checks every domain node of every component against the expected factor F(x)
    // checkNormal false: the normal component is not checked (2D layers change it, see divB)
    template<typename FactorOf>
    void expectMasked(FactorOf&& factorOf, std::size_t normal = 0, bool checkNormal = true)
    {
        for (auto const c : {Component::X, Component::Y, Component::Z})
        {
            auto const ic = static_cast<std::size_t>(c);
            if (ic == normal and !checkNormal)
                continue;
            auto& Bc = B(c);
            auto& Rc = Bref(c);
            layout.evalOnBox(Bc, [&](auto const&... ijk) {
                auto const x
                    = layout.fieldNodeCoordinates(Bc, layout.localToAMR(Point{ijk...}.as_signed()));
                auto const F        = ic == normal ? 1.0 : factorOf(x);
                auto const expected = B0[ic] + F * (Rc(ijk...) - B0[ic]);
                EXPECT_NEAR(expected, Bc(ijk...), 1e-14) << "component " << ic << " x " << x[0];
            });
        }
    }
};
} // namespace


TEST(MaskLayer, factorIsOneBeyondTheInnerEdgeAndOneMinusStrengthAtTheFace)
{
    auto const lo = lowerX(0.01);
    EXPECT_DOUBLE_EQ(0.99, lo.factor(0.0));
    EXPECT_DOUBLE_EQ(0.99, lo.factor(-0.3)); // beyond the face: the face value
    EXPECT_DOUBLE_EQ(1.0 - 0.01 * 0.25, lo.factor(0.5));
    EXPECT_DOUBLE_EQ(1.0, lo.factor(1.0));
    EXPECT_DOUBLE_EQ(1.0, lo.factor(3.0));

    auto const up = upperX(0.01);
    EXPECT_DOUBLE_EQ(0.99, up.factor(5.0));
    EXPECT_DOUBLE_EQ(1.0 - 0.01 * 0.25, up.factor(4.5));
    EXPECT_DOUBLE_EQ(1.0, up.factor(4.0));

    // the ramp starts flat at the inner edge (little reflection there)
    auto const h = 1e-4;
    EXPECT_NEAR(1.0, lo.factor(1.0 - h), 1e-9);
}


TEST(MaskLayer, masksTangentialB1OnlyInTheLayer1D)
{
    Fixture<1> f;
    MaskLayers<1>{{lowerX(0.04)}}(f.layout, f.B);
    f.expectMasked([&](auto const& x) { return lowerX(0.04).factor(x[0]); });
}


TEST(MaskLayer, upperFaceIsTheMirror1D)
{
    Fixture<1> f;
    MaskLayers<1>{{upperX(0.04)}}(f.layout, f.B);
    f.expectMasked([&](auto const& x) { return upperX(0.04).factor(x[0]); });
}


TEST(MaskLayer, bothFacesMultiplyTheirFactors2D)
{
    Fixture<2> f;
    MaskLayers<2>{{lowerX<2>(0.3), upperX<2>(0.5)}}(f.layout, f.B);
    f.expectMasked(
        [&](auto const& x) { return lowerX<2>(0.3).factor(x[0]) * upperX<2>(0.5).factor(x[0]); },
        /*normal=*/0, /*checkNormal=*/false);
}


TEST(MaskLayer, theWindIsLeftAlone)
{
    // B = B0 everywhere: nothing to mask, B is unchanged bit for bit
    Fixture<2> f;
    for (auto const c : {Component::X, Component::Y, Component::Z})
    {
        auto& Bc = f.B(c);
        f.layout.evalOnGhostBox(
            Bc, [&](auto const&... ijk) { Bc(ijk...) = B0[static_cast<std::size_t>(c)]; });
    }
    MaskLayers<2>{{lowerX<2>(1.0)}}(f.layout, f.B);
    for (auto const c : {Component::X, Component::Y, Component::Z})
    {
        auto& Bc = f.B(c);
        f.layout.evalOnGhostBox(Bc, [&](auto const&... ijk) {
            EXPECT_EQ(B0[static_cast<std::size_t>(c)], Bc(ijk...));
        });
    }
}


TEST(MaskLayer, aLayerAlongYMasksXAndZ2D)
{
    Fixture<2> f;
    MaskLayer<2> const lowerY{1, true, 0.0, 2.0, 0.1, uniformProfiles<2>(B0)};
    MaskLayers<2>{{lowerY}}(f.layout, f.B);
    f.expectMasked([&](auto const& x) { return lowerY.factor(x[1]); }, /*normal=*/1,
                   /*checkNormal=*/false);
}


TEST(MaskLayer, repeatedStepsFadeTheWaveAtTheFace)
{
    // after N steps B1 at a node is (F)^N times its first value: the packet fades
    Fixture<1> f;
    MaskLayers<1> const masks{{lowerX(0.01)}};
    for (int i = 0; i < 300; ++i)
        masks(f.layout, f.B);
    f.expectMasked([&](auto const& x) { return std::pow(lowerX(0.01).factor(x[0]), 300); });
}


TEST(MaskLayer, twoHalfStepsMaskLikeOneFullStep)
{
    // a level-1 step is half a level-0 step: F^(1/2) twice must equal F once
    Fixture<1> f;
    MaskLayers<1> masks{{lowerX(0.04)}};
    masks.timeStep = 0.01;
    EXPECT_DOUBLE_EQ(0.5, masks.steps(0.005));
    masks(f.layout, f.B, masks.steps(0.005));
    masks(f.layout, f.B, masks.steps(0.005));
    f.expectMasked([&](auto const& x) { return lowerX(0.04).factor(x[0]); });
}


TEST(MaskLayer, aPatchFarFromTheLayerIsUntouched)
{
    // a patch at AMR cells [100, 149] (x in [10, 15]): the layer [0, 1) does not reach it
    Layout_t<1> layout{{{0.1}}, {{50}}, {10.}, Box<int, 1>{{100}, {149}}};
    UsableVecField<1> B{"B", layout, HybridQuantity::Vector::B};
    auto& By = B(Component::Y);
    layout.evalOnGhostBox(By, [&](auto const&... ijk) { By(ijk...) = 7.0; });
    MaskLayers<1>{{lowerX(1.0)}}(layout, B);
    layout.evalOnGhostBox(By, [&](auto const&... ijk) { EXPECT_EQ(7.0, By(ijk...)); });
}


TEST(MaskLayer, aLayerAlongADirectionTheRunDoesNotHaveIsRefused)
{
    Fixture<1> f;
    MaskLayer<1> const alongY{1, true, 0.0, 1.0, 0.1, uniformProfiles<1>(B0)};
    EXPECT_THROW((MaskLayers<1>{{alongY}}(f.layout, f.B)), std::runtime_error);
}


TEST(MaskLayer, readFromTheDict)
{
    PHARE::initializer::PHAREDict algo;
    EXPECT_TRUE(MaskLayers<1>::FROM(algo).empty());

    algo["mask_layers"]["count"] = std::size_t{1};
    auto& l                      = algo["mask_layers"]["0"];
    l["direction"]               = 0;
    l["lower"]                   = false;
    l["face"]                    = 5.0;
    l["thickness"]               = 1.0;
    l["strength"]                = 0.02;
    l["B0"]["x"]                 = 1.0;
    l["B0"]["y"]                 = 0.2;
    l["B0"]["z"]                 = -0.3;
    auto const masks             = MaskLayers<1>::FROM(algo);
    ASSERT_EQ(1u, masks.layers.size());
    auto const& m = masks.layers[0];
    EXPECT_EQ(0u, m.direction);
    EXPECT_FALSE(m.lower);
    EXPECT_EQ(5.0, m.face);
    EXPECT_EQ(1.0, m.thickness);
    EXPECT_EQ(0.02, m.strength);
    EXPECT_EQ(B0, uniformValues(m.B0));
    EXPECT_EQ(1.0, masks.steps(0.3)); // no time_step: F once per call
    algo["mask_layers"]["time_step"] = 0.01;
    EXPECT_DOUBLE_EQ(0.5, MaskLayers<1>::FROM(algo).steps(0.005));

    l["strength"] = 0.0;
    EXPECT_THROW(MaskLayers<1>::FROM(algo), std::runtime_error);
    l["strength"] = 1.5;
    EXPECT_THROW(MaskLayers<1>::FROM(algo), std::runtime_error);
    l["strength"]  = 0.02;
    l["thickness"] = 0.0;
    EXPECT_THROW(MaskLayers<1>::FROM(algo), std::runtime_error);
}



// ---- the ion mask: v <- v - (1 - F)(V - V0), w <- w (n0 + F (n - n0)) / n ----
namespace
{
using Ions1D = UsableIons_t<ParticleArray<1>, 1>;

// uniform moments n = 2, V = (1, 0.3, 0) for every population; wind n0 = 1, V0 = (0.5, 0, 0)
constexpr double nIons = 2.0;
constexpr std::array<double, 3> Vions{1.0, 0.3, 0.0};
constexpr std::array<double, 3> V0wind{0.5, 0.0, 0.0};

void uniformMoments(Layout_t<1> const& layout, Ions1D& ions, double const n = nIons,
                    std::array<double, 3> const& V = Vions)
{
    for (auto& pop : ions)
    {
        layout.evalOnGhostBox(pop.particleDensity(),
                              [&](auto const&... ijk) { pop.particleDensity()(ijk...) = n; });
        for (auto const c : {Component::X, Component::Y, Component::Z})
        {
            auto& Fc = pop.flux()(c);
            layout.evalOnGhostBox(
                Fc, [&](auto const&... ijk) { Fc(ijk...) = n * V[static_cast<std::size_t>(c)]; });
        }
    }
}

// particles at x = 0.05, 0.55 (in the layer, 1 thick) and 2.05 (beyond it)
void threeParticles(Ions1D& ions)
{
    for (auto& pop : ions)
        for (int const cell : {0, 5, 20})
            pop.domainParticles().push_back(Particle<1>{0.5, {cell}, {0.5}, {1.2, 0.1, -0.2}});
}

MaskLayer<1> lowerXWithWind(std::string const& population)
{
    auto layer = lowerX(0.01);
    layer.winds.push_back({population, FaceProfile<1>{1.0}, uniformProfiles<1>(V0wind)});
    return layer;
}
} // namespace


TEST(MaskLayer, theIonsOfTheWindPopulationAreMaskedInTheLayerOnly)
{
    auto const layout = makeLayout<1>();
    Ions1D ions{layout, "protons"};
    uniformMoments(layout, ions);
    threeParticles(ions);
    MaskLayers<1> const masks{{lowerXWithWind("protons")}};
    EXPECT_TRUE(masks.masksIons());
    masks.maskIons(layout, ions);

    auto const& layer = masks.layers[0];
    for (auto const& pop : ions)
        for (auto const& p : pop.domainParticles())
        {
            double const x = (p.iCell[0] + p.delta[0]) * 0.1;
            double const F = layer.factor(x);
            std::array<double, 3> const v0{1.2, 0.1, -0.2};
            for (std::size_t c = 0; c < 3; ++c)
                EXPECT_NEAR(v0[c] - (1. - F) * (Vions[c] - V0wind[c]), p.v[c], 1e-14) << x;
            EXPECT_NEAR(0.5 * (1. + F * (nIons - 1.)) / nIons, p.weight, 1e-14) << x;
            if (x > 1.)
            {
                EXPECT_EQ(1.0, F);
                EXPECT_EQ(0.5, p.weight);
            }
            else
                EXPECT_LT(F, 1.0);
        }
}

TEST(MaskLayer, theIonMaskLeavesTheWindAlone)
{
    // n = n0 and V = V0: nothing to damp, the particles are unchanged (thermal spread kept)
    auto const layout = makeLayout<1>();
    Ions1D ions{layout, "protons"};
    uniformMoments(layout, ions, 1.0, V0wind);
    threeParticles(ions);
    MaskLayers<1>{{lowerXWithWind("protons")}}.maskIons(layout, ions);
    for (auto const& pop : ions)
        for (auto const& p : pop.domainParticles())
        {
            EXPECT_NEAR(0.5, p.weight, 1e-15);
            EXPECT_NEAR(1.2, p.v[0], 1e-15);
            EXPECT_NEAR(0.1, p.v[1], 1e-15);
            EXPECT_NEAR(-0.2, p.v[2], 1e-15);
        }
}

TEST(MaskLayer, onlyTheWindPopulationsAreMasked)
{
    // a population the face does not inject ("alpha") is left alone (one population per
    // UsableIons: its population vector is not safe with several)
    auto const layout = makeLayout<1>();
    Ions1D ions{layout, "alpha"};
    uniformMoments(layout, ions);
    threeParticles(ions);
    MaskLayers<1> const masks{{lowerXWithWind("protons")}};
    masks.maskIons(layout, ions);
    for (auto const& pop : ions)
        for (auto const& p : pop.domainParticles())
        {
            EXPECT_EQ(0.5, p.weight);
            EXPECT_EQ(1.2, p.v[0]);
        }
}

TEST(MaskLayer, aLayerWithoutWindLeavesTheIonsAlone)
{
    auto const layout = makeLayout<1>();
    Ions1D ions{layout, "protons"};
    uniformMoments(layout, ions);
    threeParticles(ions);
    MaskLayers<1> const masks{{lowerX(0.01)}};
    EXPECT_FALSE(masks.masksIons());
    masks.maskIons(layout, ions);
    for (auto const& pop : ions)
        for (auto const& p : pop.domainParticles())
            EXPECT_EQ(0.5, p.weight);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}


// ---- B0 and the wind given as functions f(x, t): read at the masked point and time ----
namespace
{
// f(x, t) = a + b x + c t, as pyphare gives a user function: one value per point
template<int a10, int b10, int c10>
std::shared_ptr<Span<double>> linear(Span<double const> const& x, double const t)
{
    std::vector<double> values(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        values[i] = 0.1 * (a10 + b10 * x[i] + c10 * t);
    return std::make_shared<VectorSpan<double>>(std::move(values));
}
} // namespace

TEST(MaskLayer, aFunctionB0IsReadAtEachMaskedNodeAtTheGivenTime)
{
    Fixture<1> f;
    auto layer        = lowerX(0.04);
    layer.B0[1]       = FaceProfile<1>::fromUserFunction(linear<2, 5, 10>); // 0.2 + 0.5 x + t
    double const time = 0.7;
    MaskLayers<1>{{layer}}(f.layout, f.B, 1., time);

    auto const& By  = f.B(Component::Y);
    auto const& Ref = f.Bref(Component::Y);
    f.layout.evalOnBox(By, [&](auto const&... ijk) {
        auto const x
            = f.layout.fieldNodeCoordinates(By, f.layout.localToAMR(Point{ijk...}.as_signed()));
        double const b0       = 0.2 + 0.5 * x[0] + time;
        double const F        = layer.factor(x[0]);
        double const expected = F < 1. ? b0 + F * (Ref(ijk...) - b0) : Ref(ijk...);
        EXPECT_NEAR(expected, By(ijk...), 1e-14) << "x " << x[0];
    });
}

TEST(MaskLayer, aFunctionWindIsReadAtEachMaskedParticleAtTheGivenTime)
{
    auto const layout = makeLayout<1>();
    Ions1D ions{layout, "protons"};
    uniformMoments(layout, ions);
    threeParticles(ions);
    auto layer = lowerX(0.01);
    // n0 = 1 + 0.1 t, V0x = 0.5 + 0.1 x
    layer.winds.push_back({"protons", FaceProfile<1>::fromUserFunction(linear<10, 0, 1>),
                           std::array{FaceProfile<1>::fromUserFunction(linear<5, 1, 0>),
                                      FaceProfile<1>{0.}, FaceProfile<1>{0.}}});
    double const time = 2.0;
    MaskLayers<1>{{layer}}.maskIons(layout, ions, 1., time);

    for (auto const& pop : ions)
        for (auto const& p : pop.domainParticles())
        {
            double const x  = (p.iCell[0] + p.delta[0]) * 0.1;
            double const F  = layer.factor(x);
            double const n0 = 1. + 0.1 * time;
            std::array<double, 3> const V0{0.5 + 0.1 * x, 0., 0.};
            std::array<double, 3> const v0{1.2, 0.1, -0.2};
            for (std::size_t c = 0; c < 3; ++c)
                EXPECT_NEAR(v0[c] - (1. - F) * (Vions[c] - V0[c]), p.v[c], 1e-14) << x;
            EXPECT_NEAR(0.5 * (n0 + F * (nIons - n0)) / nIons, p.weight, 1e-14) << x;
        }
}

TEST(MaskLayer, functionsAreReadFromTheDict)
{
    PHARE::initializer::PHAREDict algo;
    algo["mask_layers"]["count"] = std::size_t{1};
    auto& l                      = algo["mask_layers"]["0"];
    l["direction"]               = 0;
    l["lower"]                   = true;
    l["face"]                    = 0.0;
    l["thickness"]               = 1.0;
    l["strength"]                = 0.02;
    l["B0"]["x"]                 = 1.0;
    l["B0"]["y"]                 = PHARE::initializer::SpaceTimeFunction<1>{linear<2, 5, 10>};
    l["B0"]["z"]                 = -0.3;
    auto const masks             = MaskLayers<1>::FROM(algo);
    auto const& B0f              = masks.layers[0].B0;
    EXPECT_TRUE(B0f[0].isUniform());
    EXPECT_FALSE(B0f[1].isUniform());
    FaceProfile<1>::points_type const at{std::vector<double>{0.4}};
    EXPECT_NEAR(0.2 + 0.5 * 0.4 + 1.5, B0f[1].at(at, 1.5)[0], 1e-14);
}



// --- 2D: the in-plane B_t is masked as the curl of a potential, div B kept (curlMask_) ---------
namespace
{
// discrete div B on every domain cell of a 2D patch (Yee: B_x primal x dual y, B_y dual x primal y)
std::vector<double> divB(Layout_t<2> const& layout, UsableVecField<2>& B)
{
    auto& Bx       = B(Component::X);
    auto& By       = B(Component::Y);
    auto const dl  = layout.meshSize();
    auto const px  = layout.physicalStartIndex(QtyCentering::primal, Direction::X);
    auto const py  = layout.physicalStartIndex(QtyCentering::primal, Direction::Y);
    auto const qx  = layout.physicalStartIndex(QtyCentering::dual, Direction::X);
    auto const qy  = layout.physicalStartIndex(QtyCentering::dual, Direction::Y);
    auto const box = layout.AMRBox();
    std::vector<double> out;
    for (std::uint32_t i = 0; i <= static_cast<std::uint32_t>(box.upper[0] - box.lower[0]); ++i)
        for (std::uint32_t j = 0; j <= static_cast<std::uint32_t>(box.upper[1] - box.lower[1]); ++j)
            out.push_back((Bx(px + i + 1, qy + j) - Bx(px + i, qy + j)) / dl[0]
                          + (By(qx + i, py + j + 1) - By(qx + i, py + j)) / dl[1]);
    return out;
}

// B1 varying along x AND y, so masking B_x along y changes d(B_x)/dx
void fillXY(Layout_t<2> const& layout, UsableVecField<2>& B)
{
    for (auto const c : {Component::X, Component::Y, Component::Z})
    {
        auto const ic = static_cast<std::size_t>(c);
        auto& Bc      = B(c);
        layout.evalOnGhostBox(Bc, [&](auto const&... ijk) {
            auto const x
                = layout.fieldNodeCoordinates(Bc, layout.localToAMR(Point{ijk...}.as_signed()));
            Bc(ijk...)
                = B0[ic] + 0.3 * std::sin(2. * x[0] + 0.7 * ic) * std::cos(1.3 * x[1]) + 0.1 * x[1];
        });
    }
}

double worstDivBChange(std::vector<double> const& before, std::vector<double> const& after)
{
    double worst = 0.;
    for (std::size_t k = 0; k < after.size(); ++k)
        worst = std::max(worst, std::abs(after[k] - before[k]));
    return worst;
}
} // namespace


TEST(MaskLayer, theMaskKeepsDivBToRoundOff2D)
{
    // y faces and x faces, strength 0.5 and 300 steps: the B_t-only mask moved div B by ~1e-1
    // here; the curl mask must keep it to 1e-13
    for (std::size_t const d : {0u, 1u})
        for (bool const lower : {true, false})
        {
            Fixture<2> f;
            fillXY(f.layout, f.B);
            auto const before = divB(f.layout, f.B);
            double const face = lower ? 0.0 : (d == 0 ? 5.0 : 8.0);
            MaskLayers<2> const masks{
                {MaskLayer<2>{d, lower, face, 2.4, 0.5, uniformProfiles<2>(B0)}}};
            for (int i = 0; i < 300; ++i)
                masks(f.layout, f.B);
            EXPECT_LT(worstDivBChange(before, divB(f.layout, f.B)), 1e-13)
                << "normal " << d << (lower ? " lower" : " upper");
        }
}


TEST(MaskLayer, theTangentialBIsMaskedAsBeforeIn2D)
{
    // the curl form gives B_t exactly the B_t-only mask, B_z too
    Fixture<2> f;
    fillXY(f.layout, f.B);
    fillXY(f.layout, f.Bref);
    MaskLayer<2> const upperY{1, false, 8.0, 2.4, 0.2, uniformProfiles<2>(B0)};
    MaskLayers<2>{{upperY}}(f.layout, f.B);
    f.expectMasked([&](auto const& x) { return upperY.factor(x[1]); }, /*normal=*/1,
                   /*checkNormal=*/false);
}


TEST(MaskLayer, beyondTheLayerTheNormalBIsUntouched2D)
{
    // B_n changes by -d_t Phi, and Phi = 0 beyond the inner edge
    Fixture<2> f;
    fillXY(f.layout, f.B);
    fillXY(f.layout, f.Bref);
    MaskLayers<2>{{MaskLayer<2>{0, true, 0.0, 1.0, 0.5, uniformProfiles<2>(B0)}}}(f.layout, f.B);
    auto& Bx = f.B(Component::X);
    f.layout.evalOnBox(Bx, [&](auto const&... ijk) {
        auto const x
            = f.layout.fieldNodeCoordinates(Bx, f.layout.localToAMR(Point{ijk...}.as_signed()));
        if (x[0] >= 1.0)
        {
            EXPECT_EQ(f.Bref(Component::X)(ijk...), Bx(ijk...)) << x[0];
        }
    });
}


TEST(MaskLayer, aPatchThatDoesNotHoldTheWholeLayerIsRefused2D)
{
    // patch y in [0, 2] (10 cells of 0.2), layer 2.4 thick: the inner edge is in another patch
    Layout_t<2> layout{{{0.1, 0.2}}, {{50, 10}}, {0., 0.}, Box<int, 2>{{0, 0}, {49, 9}}};
    UsableVecField<2> B{"B", layout, HybridQuantity::Vector::B};
    fillXY(layout, B);
    EXPECT_THROW(
        (MaskLayers<2>{{MaskLayer<2>{1, true, 0.0, 2.4, 0.5, uniformProfiles<2>(B0)}}}(layout, B)),
        std::runtime_error);
}


namespace
{
// B0_x(x, y, t) = 0.2 + 0.5 x + t: varies along a y face
std::shared_ptr<Span<double>> b0xAlongTheFace(Span<double const> const& x,
                                              Span<double const> const&, double const t)
{
    std::vector<double> values(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        values[i] = 0.2 + 0.5 * x[i] + t;
    return std::make_shared<VectorSpan<double>>(std::move(values));
}
} // namespace


TEST(MaskLayer, aFunctionB0IsReadAtEachBtNodeAndDivBIsKept2D)
{
    Fixture<2> f;
    fillXY(f.layout, f.B);
    fillXY(f.layout, f.Bref);
    auto const before = divB(f.layout, f.B);
    MaskLayer<2> layer{1, true, 0.0, 2.4, 0.3, uniformProfiles<2>(B0)};
    layer.B0[0]       = FaceProfile<2>::fromUserFunction(b0xAlongTheFace);
    double const time = 0.7;
    MaskLayers<2>{{layer}}(f.layout, f.B, 1., time);

    EXPECT_LT(worstDivBChange(before, divB(f.layout, f.B)), 1e-13);
    auto const& Bx  = f.B(Component::X);
    auto const& Ref = f.Bref(Component::X);
    f.layout.evalOnBox(Bx, [&](auto const&... ijk) {
        auto const x
            = f.layout.fieldNodeCoordinates(Bx, f.layout.localToAMR(Point{ijk...}.as_signed()));
        double const b0       = 0.2 + 0.5 * x[0] + time;
        double const F        = layer.factor(x[1]);
        double const expected = F < 1. ? b0 + F * (Ref(ijk...) - b0) : Ref(ijk...);
        EXPECT_NEAR(expected, Bx(ijk...), 1e-13) << "x " << x[0] << " y " << x[1];
    });
}


// --- 2D, a layer split over several patches: one table for the level (curlTable, curlContribute
// on every patch, the sum, curlApply on every patch), as the solver does on level 0 -------------
namespace
{
using Masks2 = MaskLayers<2>;

struct SubPatch
{
    Layout_t<2> layout;
    UsableVecField<2> B;
    SubPatch(std::array<int, 2> lo, std::array<int, 2> up, std::array<double, 2> dl = {0.1, 0.2})
        : layout{{{dl[0], dl[1]}},
                 {{static_cast<std::uint32_t>(up[0] - lo[0] + 1),
                   static_cast<std::uint32_t>(up[1] - lo[1] + 1)}},
                 {lo[0] * dl[0], lo[1] * dl[1]},
                 Box<int, 2>{{lo[0], lo[1]}, {up[0], up[1]}}}
        , B{"B", layout, HybridQuantity::Vector::B}
    {
    }
};

template<std::size_t dim>
auto boxesOf(auto const& patches)
{
    std::vector<Box<int, dim>> boxes;
    for (auto const& p : patches)
        boxes.push_back(p->layout.AMRBox());
    return boxes;
}

// the 50 x 40 domain of makeLayout<2>, cut in 3 x 2 patches (x: 10 | 10 | 30 cells, y: 20 | 20)
std::vector<std::unique_ptr<SubPatch>> sixPatches()
{
    std::vector<std::unique_ptr<SubPatch>> patches;
    for (auto const [x0, x1] : {std::pair{0, 9}, std::pair{10, 19}, std::pair{20, 49}})
        for (auto const [y0, y1] : {std::pair{0, 19}, std::pair{20, 39}})
            patches.push_back(std::make_unique<SubPatch>(std::array{x0, y0}, std::array{x1, y1}));
    return patches;
}

// what the solver does on level 0, one layer after the other
void maskLevel(Masks2 const& masks, std::vector<std::unique_ptr<SubPatch>>& patches,
               bool periodicAlongT = false)
{
    for (auto const& layer : masks.layers)
    {
        auto const d = layer.direction;
        auto const t = 1 - d;
        std::array<bool, 2> periodic{};
        periodic[t] = periodicAlongT;
        auto table  = Masks2::levelTable(layer, {0, 0}, {49, 39}, d == 0 ? 0.1 : 0.2, periodic,
                                         boxesOf<2>(patches));
        Masks2::checkCoverage(layer, table, "test level");
        for (auto& p : patches)
        {
            Masks2::maskDirect(layer, p->layout, p->B, 1., 0.);
            Masks2::curlContribute(layer, p->layout, p->B, 1., 0., table);
        }
        // (the MPI sum: one table here)
        for (auto& p : patches)
            Masks2::curlApply(layer, p->layout, p->B, table);
    }
}

// value of component c of the big patch at the node of sub-patch p's local index ijk
template<typename... Idx>
double bigAt(UsableVecField<2>& big, Component c, SubPatch const& p, Idx... ijk)
{
    std::array<std::uint32_t, 2> const local{static_cast<std::uint32_t>(ijk)...};
    return big(c)(local[0] + static_cast<std::uint32_t>(p.layout.AMRBox().lower[0]),
                  local[1] + static_cast<std::uint32_t>(p.layout.AMRBox().lower[1]));
}
} // namespace


TEST(MaskLayer, aLayerOverSeveralPatchesGivesTheOnePatchResultBitForBit2D)
{
    // x-lower layer 24 cells (patches of 10 cells along x), y-upper layer 12 cells (patches of
    // 20 along y): the six-patch level gives the same B as one patch holding everything
    Masks2 const masks{{MaskLayer<2>{0, true, 0.0, 2.4, 0.3, uniformProfiles<2>(B0)},
                        MaskLayer<2>{1, false, 8.0, 2.4, 0.2, uniformProfiles<2>(B0)}}};
    Fixture<2> big;
    fillXY(big.layout, big.B);
    masks(big.layout, big.B);

    auto patches = sixPatches();
    for (auto& p : patches)
        fillXY(p->layout, p->B);
    auto const before = [&] {
        std::vector<std::vector<double>> v;
        for (auto& p : patches)
            v.push_back(divB(p->layout, p->B));
        return v;
    }();
    maskLevel(masks, patches);

    for (std::size_t i = 0; i < patches.size(); ++i)
    {
        auto& p = *patches[i];
        for (auto const c : {Component::X, Component::Y, Component::Z})
            p.layout.evalOnBox(p.B(c), [&](auto const&... ijk) {
                EXPECT_EQ(bigAt(big.B, c, p, ijk...), p.B(c)(ijk...))
                    << "patch " << i << " component " << static_cast<int>(c);
            });
        EXPECT_LT(worstDivBChange(before[i], divB(p.layout, p.B)), 1e-13) << "patch " << i;
    }
}


TEST(MaskLayer, theOnePatchMaskStillRefusesAPatchThatCutsTheLayer2D)
{
    // the per-patch path (refined levels) keeps its refusal; the level-wide table is the way
    auto patches = sixPatches();
    fillXY(patches[0]->layout, patches[0]->B);
    Masks2 const masks{{MaskLayer<2>{0, true, 0.0, 2.4, 0.3, uniformProfiles<2>(B0)}}};
    EXPECT_THROW(masks(patches[0]->layout, patches[0]->B), std::runtime_error);
}


TEST(MaskLayer, periodicAlongTheFaceBothCopiesOfTheEndNodeGetTheSameChange2D)
{
    // y periodic (8 long): B1 periodic in y; the node y = 0 (first patch) and y = 8 (last patch)
    // are one node: their B_y (the tangential B, primal y) must change by the same amount
    auto fill = [](Layout_t<2> const& layout, UsableVecField<2>& B) {
        for (auto const c : {Component::X, Component::Y, Component::Z})
        {
            auto const ic = static_cast<std::size_t>(c);
            auto& Bc      = B(c);
            layout.evalOnGhostBox(Bc, [&](auto const&... ijk) {
                auto const x
                    = layout.fieldNodeCoordinates(Bc, layout.localToAMR(Point{ijk...}.as_signed()));
                Bc(ijk...)
                    = B0[ic]
                      + 0.3 * std::sin(2. * x[0] + 0.7 * ic) * std::cos(2. * M_PI * x[1] / 8.);
            });
        }
    };
    Masks2 const masks{{MaskLayer<2>{0, true, 0.0, 2.4, 0.3, uniformProfiles<2>(B0)}}};
    auto patches = sixPatches();
    std::vector<std::vector<double>> before;
    for (auto& p : patches)
    {
        fill(p->layout, p->B);
        before.push_back(divB(p->layout, p->B));
    }
    auto& L       = *patches[0]; // x in [0, 9], y in [0, 19]: holds the node y = 0
    auto& U       = *patches[1]; // x in [0, 9], y in [20, 39]: holds the node y = 8 (local 20)
    auto const py = L.layout.physicalStartIndex(QtyCentering::primal, Direction::Y);
    auto const qx = L.layout.physicalStartIndex(QtyCentering::dual, Direction::X);
    std::vector<double> low, up;
    for (std::uint32_t i = 0; i < 10; ++i)
    {
        low.push_back(L.B(Component::Y)(qx + i, py));
        up.push_back(U.B(Component::Y)(qx + i, py + 20));
    }
    maskLevel(masks, patches, /*periodicAlongT=*/true);
    for (std::uint32_t i = 0; i < 10; ++i)
    {
        EXPECT_EQ(low[i], up[i]) << "x cell " << i << " (before)";
        EXPECT_EQ(L.B(Component::Y)(qx + i, py) - low[i],
                  U.B(Component::Y)(qx + i, py + 20) - up[i])
            << "x cell " << i;
        EXPECT_NE(L.B(Component::Y)(qx + i, py), low[i]) << "x cell " << i << " not masked";
    }
    for (std::size_t i = 0; i < patches.size(); ++i)
        EXPECT_LT(worstDivBChange(before[i], divB(patches[i]->layout, patches[i]->B)), 1e-13);
}



// --- a fine level that stops along t inside the domain (its edge row has one writer only) ------
TEST(MaskLayer, aLevelThatStopsAlongTheFaceGivesTheOnePatchResultOnItsEdge2D)
{
    // x-lower layer 24 cells; the "level" covers y in [0, 19] only, in two patches along y. Its
    // top node row (y = 20) is held by one patch: it must get the same Phi as a single patch
    // covering x [0, 49] x y [0, 19]
    Masks2 const masks{{MaskLayer<2>{0, true, 0.0, 2.4, 0.3, uniformProfiles<2>(B0)}}};
    SubPatch ref{{0, 0}, {49, 19}};
    fillXY(ref.layout, ref.B);
    masks(ref.layout, ref.B);

    std::vector<std::unique_ptr<SubPatch>> patches;
    patches.push_back(std::make_unique<SubPatch>(std::array{0, 0}, std::array{49, 9}));
    patches.push_back(std::make_unique<SubPatch>(std::array{0, 10}, std::array{49, 19}));
    for (auto& p : patches)
        fillXY(p->layout, p->B);
    maskLevel(masks, patches);

    for (auto& p : patches)
        for (auto const c : {Component::X, Component::Y, Component::Z})
            p->layout.evalOnBox(p->B(c), [&](auto const&... ijk) {
                std::array<std::uint32_t, 2> const l{static_cast<std::uint32_t>(ijk)...};
                auto const dy = static_cast<std::uint32_t>(p->layout.AMRBox().lower[1]);
                EXPECT_EQ(ref.B(c)(l[0], l[1] + dy), p->B(c)(ijk...))
                    << "component " << static_cast<int>(c);
            });
}


TEST(MaskLayer, theTableOfALevelCoversOnlyItsPatchesInTheLayer2D)
{
    // layer of 24 cells at x = 0, domain 50 x 40, periodic along y
    MaskLayer<2> const layer{0, true, 0.0, 2.4, 0.3, uniformProfiles<2>(B0)};
    auto const tableOf = [&](std::vector<Box<int, 2>> const& boxes) {
        return Masks2::levelTable(layer, {0, 0}, {49, 39}, 0.1, {false, true}, boxes);
    };
    // rows 10 .. 19 (11 nodes); the patch beyond the layer does not count
    auto const part = tableOf({{{0, 10}, {29, 19}}, {{30, 0}, {49, 39}}});
    EXPECT_EQ(11u * 24u, part.buf.size());
    EXPECT_FALSE(part.periodic[1]);

    // two patches over the full period: the end node is the first one, held by both
    auto const full = tableOf({{{0, 0}, {29, 19}}, {{0, 20}, {29, 39}}});
    EXPECT_EQ(40u * 24u, full.buf.size());
    EXPECT_EQ(2, full.count[full.sumAt(0, full.row(1, {0, 40}), 0)]);
    EXPECT_EQ(1, full.count[full.sumAt(0, full.row(1, {0, 5}), 0)]);

    EXPECT_TRUE(tableOf({{{30, 0}, {49, 39}}}).buf.empty());
}


TEST(MaskLayer, aLevelThatCutsTheLayerAlongItsNormalIsRefused2D)
{
    // a 24-cell layer, a level holding only x in [0, 9]: rows covered on part of the layer
    Masks2 const masks{{MaskLayer<2>{0, true, 0.0, 2.4, 0.3, uniformProfiles<2>(B0)}}};
    std::vector<std::unique_ptr<SubPatch>> patches;
    patches.push_back(std::make_unique<SubPatch>(std::array{0, 0}, std::array{9, 39}));
    fillXY(patches[0]->layout, patches[0]->B);
    EXPECT_THROW(maskLevel(masks, patches), std::runtime_error);
}


// --- 3D: two potentials, one per tangential direction ------------------------------------------
namespace
{
using Masks3 = MaskLayers<3>;

// 24 x 16 x 12 cells of 0.1 x 0.2 x 0.25: [0, 2.4] x [0, 3.2] x [0, 3]
struct Patch3
{
    Layout_t<3> layout;
    UsableVecField<3> B;
    Patch3(std::array<int, 3> lo, std::array<int, 3> up)
        : layout{{{0.1, 0.2, 0.25}},
                 {{static_cast<std::uint32_t>(up[0] - lo[0] + 1),
                   static_cast<std::uint32_t>(up[1] - lo[1] + 1),
                   static_cast<std::uint32_t>(up[2] - lo[2] + 1)}},
                 {lo[0] * 0.1, lo[1] * 0.2, lo[2] * 0.25},
                 Box<int, 3>{{lo[0], lo[1], lo[2]}, {up[0], up[1], up[2]}}}
        , B{"B", layout, HybridQuantity::Vector::B}
    {
        for (auto const c : {Component::X, Component::Y, Component::Z})
        {
            auto const ic = static_cast<std::size_t>(c);
            auto& Bc      = B(c);
            layout.evalOnGhostBox(Bc, [&](auto const&... ijk) {
                auto const x
                    = layout.fieldNodeCoordinates(Bc, layout.localToAMR(Point{ijk...}.as_signed()));
                Bc(ijk...) = B0[ic]
                             + 0.3 * std::sin(2. * x[0] + 0.7 * ic) * std::cos(1.3 * x[1])
                                   * std::cos(0.9 * x[2] + 0.2 * ic)
                             + 0.05 * x[1] - 0.04 * x[2];
            });
        }
    }
};

std::vector<double> divB3(Patch3& p)
{
    auto& L        = p.layout;
    auto const dl  = L.meshSize();
    auto const box = L.AMRBox();
    std::array<std::uint32_t, 3> P, Q;
    for (std::size_t k = 0; k < 3; ++k)
    {
        P[k] = L.physicalStartIndex(QtyCentering::primal, static_cast<Direction>(k));
        Q[k] = L.physicalStartIndex(QtyCentering::dual, static_cast<Direction>(k));
    }
    auto& Bx = p.B(Component::X);
    auto& By = p.B(Component::Y);
    auto& Bz = p.B(Component::Z);
    std::vector<double> out;
    for (std::uint32_t i = 0; i <= static_cast<std::uint32_t>(box.upper[0] - box.lower[0]); ++i)
        for (std::uint32_t j = 0; j <= static_cast<std::uint32_t>(box.upper[1] - box.lower[1]); ++j)
            for (std::uint32_t k = 0; k <= static_cast<std::uint32_t>(box.upper[2] - box.lower[2]);
                 ++k)
                out.push_back(
                    (Bx(P[0] + i + 1, Q[1] + j, Q[2] + k) - Bx(P[0] + i, Q[1] + j, Q[2] + k))
                        / dl[0]
                    + (By(Q[0] + i, P[1] + j + 1, Q[2] + k) - By(Q[0] + i, P[1] + j, Q[2] + k))
                          / dl[1]
                    + (Bz(Q[0] + i, Q[1] + j, P[2] + k + 1) - Bz(Q[0] + i, Q[1] + j, P[2] + k))
                          / dl[2]);
    return out;
}

void maskLevel3(Masks3 const& masks, std::vector<std::unique_ptr<Patch3>>& patches)
{
    double const dls[3] = {0.1, 0.2, 0.25};
    for (auto const& layer : masks.layers)
    {
        auto table = Masks3::levelTable(layer, {0, 0, 0}, {23, 15, 11}, dls[layer.direction], {},
                                        boxesOf<3>(patches));
        Masks3::checkCoverage(layer, table, "test level");
        for (auto& p : patches)
            Masks3::curlContribute(layer, p->layout, p->B, 1., 0., table);
        for (auto& p : patches)
            Masks3::curlApply(layer, p->layout, p->B, table);
    }
}
} // namespace


TEST(MaskLayer, theMaskKeepsDivBToRoundOff3D)
{
    // every normal, lower and upper faces, strength 0.5, 200 steps on one patch
    double const ends[3] = {2.4, 3.2, 3.0};
    for (std::size_t const d : {0u, 1u, 2u})
        for (bool const lower : {true, false})
        {
            Patch3 p{{0, 0, 0}, {23, 15, 11}};
            auto const before = divB3(p);
            Masks3 const masks{
                {MaskLayer<3>{d, lower, lower ? 0.0 : ends[d], 1.0, 0.5, uniformProfiles<3>(B0)}}};
            for (int i = 0; i < 200; ++i)
                masks(p.layout, p.B);
            EXPECT_LT(worstDivBChange(before, divB3(p)), 1e-12)
                << "normal " << d << (lower ? " lower" : " upper");
        }
}


TEST(MaskLayer, bothTangentialComponentsGetTheOldMaskIn3D)
{
    // y-lower face: B_x and B_z (tangential) get exactly B0 + F (B - B0); B_y is free
    Patch3 p{{0, 0, 0}, {23, 15, 11}};
    Patch3 ref{{0, 0, 0}, {23, 15, 11}};
    MaskLayer<3> const layer{1, true, 0.0, 1.2, 0.3, uniformProfiles<3>(B0)};
    Masks3{{layer}}(p.layout, p.B);
    for (auto const c : {Component::X, Component::Z})
    {
        auto const ic = static_cast<std::size_t>(c);
        auto& Bc      = p.B(c);
        p.layout.evalOnBox(Bc, [&](auto const&... ijk) {
            auto const x
                = p.layout.fieldNodeCoordinates(Bc, p.layout.localToAMR(Point{ijk...}.as_signed()));
            double const F = layer.factor(x[1]);
            EXPECT_NEAR(B0[ic] + F * (ref.B(c)(ijk...) - B0[ic]), Bc(ijk...), 1e-13)
                << "component " << ic;
        });
    }
}


TEST(MaskLayer, aLayerOverSeveralPatchesGivesTheOnePatchResultBitForBit3D)
{
    // z-upper layer 1.5 = 6 cells (patches of 4 cells along z), x-lower layer 0.8 = 8 cells
    // (patches of 12 along x), patches also cut along y: 2 x 2 x 3 patches
    Masks3 const masks{{MaskLayer<3>{2, false, 3.0, 1.5, 0.3, uniformProfiles<3>(B0)},
                        MaskLayer<3>{0, true, 0.0, 0.8, 0.2, uniformProfiles<3>(B0)}}};
    Patch3 big{{0, 0, 0}, {23, 15, 11}};
    masks(big.layout, big.B);

    std::vector<std::unique_ptr<Patch3>> patches;
    for (auto const [x0, x1] : {std::pair{0, 11}, std::pair{12, 23}})
        for (auto const [y0, y1] : {std::pair{0, 6}, std::pair{7, 15}})
            for (auto const [z0, z1] : {std::pair{0, 3}, std::pair{4, 7}, std::pair{8, 11}})
                patches.push_back(
                    std::make_unique<Patch3>(std::array{x0, y0, z0}, std::array{x1, y1, z1}));
    std::vector<std::vector<double>> before;
    for (auto& p : patches)
        before.push_back(divB3(*p));
    maskLevel3(masks, patches);

    for (std::size_t i = 0; i < patches.size(); ++i)
    {
        auto& p        = *patches[i];
        auto const off = p.layout.AMRBox().lower;
        for (auto const c : {Component::X, Component::Y, Component::Z})
            p.layout.evalOnBox(p.B(c), [&](auto const&... ijk) {
                std::array<std::uint32_t, 3> const l{static_cast<std::uint32_t>(ijk)...};
                EXPECT_EQ(big.B(c)(l[0] + static_cast<std::uint32_t>(off[0]),
                                   l[1] + static_cast<std::uint32_t>(off[1]),
                                   l[2] + static_cast<std::uint32_t>(off[2])),
                          p.B(c)(ijk...))
                    << "patch " << i << " component " << static_cast<int>(c);
            });
        EXPECT_LT(worstDivBChange(before[i], divB3(p)), 1e-12) << "patch " << i;
    }
}


// --- the mask is the same per unit length and per unit time at any mesh size: a level twice
// finer, with two steps of exponent 1/2, gives every tangential node B0 + F(x) (B - B0) ----------
TEST(MaskLayer, aFinerLevelWithHalfStepsGetsTheSameDampingAtEveryNode2D)
{
    // 100 x 80 cells of 0.05 x 0.1 (the 50 x 40 domain twice finer), in two patches along x so
    // the 24-cell (coarse) layer = 48 fine cells spans both, through the level table
    Masks2 const masks{{MaskLayer<2>{0, true, 0.0, 2.4, 0.3, uniformProfiles<2>(B0)}}};
    auto fine = [](std::array<int, 2> lo, std::array<int, 2> up) {
        auto p = std::make_unique<SubPatch>(lo, up, std::array{0.05, 0.1});
        fillXY(p->layout, p->B);
        return p;
    };
    std::vector<std::unique_ptr<SubPatch>> patches;
    patches.push_back(fine({0, 0}, {29, 79}));
    patches.push_back(fine({30, 0}, {99, 79}));
    std::vector<std::unique_ptr<SubPatch>> refs;
    refs.push_back(fine({0, 0}, {29, 79}));
    refs.push_back(fine({30, 0}, {99, 79}));

    for (int step = 0; step < 2; ++step)
    {
        auto const& layer = masks.layers[0];
        auto table = Masks2::levelTable(layer, {0, 0}, {99, 79}, 0.05, {}, boxesOf<2>(patches));
        Masks2::checkCoverage(layer, table, "fine level");
        for (auto& p : patches)
        {
            Masks2::maskDirect(layer, p->layout, p->B, 0.5, 0.);
            Masks2::curlContribute(layer, p->layout, p->B, 0.5, 0., table);
        }
        for (auto& p : patches)
            Masks2::curlApply(layer, p->layout, p->B, table);
    }
    for (std::size_t i = 0; i < patches.size(); ++i)
        for (auto const c : {Component::Y, Component::Z}) // the tangential components
        {
            auto const ic = static_cast<std::size_t>(c);
            auto& Bc      = patches[i]->B(c);
            auto& L       = patches[i]->layout;
            L.evalOnBox(Bc, [&](auto const&... ijk) {
                auto const x = L.fieldNodeCoordinates(Bc, L.localToAMR(Point{ijk...}.as_signed()));
                double const F = masks.layers[0].factor(x[0]);
                EXPECT_NEAR(B0[ic] + F * (refs[i]->B(c)(ijk...) - B0[ic]), Bc(ijk...), 1e-13)
                    << "patch " << i << " component " << ic << " x " << x[0];
            });
        }
}
