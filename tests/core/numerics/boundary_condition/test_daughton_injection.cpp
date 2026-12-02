// Tests of the pure pieces of the Daughton injection (daughton_injection.hpp): each one against an
// exact result (formula, integral, or a law that must hold for any input).

#include "core/numerics/boundary_condition/daughton_injection.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace PHARE::core::daughton;

namespace
{
// integral of f on [lo, hi], Simpson with n (even) intervals
template<typename F>
double simpson(F&& f, double const lo, double const hi, int const n = 20000)
{
    double const h = (hi - lo) / n;
    double s       = f(lo) + f(hi);
    for (int i = 1; i < n; ++i)
        s += (i % 2 ? 4. : 2.) * f(lo + i * h);
    return s * h / 3.;
}

// a full pressure tensor with off-diagonal terms (P / n positive definite)
Moments tiltedMaxwellian()
{
    Moments m;
    m.n                  = 1.3;
    m.U                  = {0.4, -0.2, 0.1};
    m.P[pairIndex(0, 0)] = 1.3 * 1.0;
    m.P[pairIndex(1, 1)] = 1.3 * 0.8;
    m.P[pairIndex(2, 2)] = 1.3 * 0.6;
    m.P[pairIndex(0, 1)] = 1.3 * 0.3;
    m.P[pairIndex(0, 2)] = 1.3 * -0.2;
    m.P[pairIndex(1, 2)] = 1.3 * 0.15;
    return m;
}

double cov(Moments const& m, std::size_t a, std::size_t b)
{
    return m.P[pairIndex(a, b)] / m.n;
}

void expectSumsNear(Sums const& expected, Sums const& actual, double const tol)
{
    EXPECT_NEAR(expected.s0, actual.s0, tol);
    for (std::size_t a = 0; a < 3; ++a)
        EXPECT_NEAR(expected.s1[a], actual.s1[a], tol);
    for (std::size_t k = 0; k < 6; ++k)
        EXPECT_NEAR(expected.s2[k], actual.s2[k], tol);
}
} // namespace



// ---------------------------------------------------------------- sums and moments

TEST(DaughtonSums, toSumsThenToMomentsGivesBackTheMoments)
{
    auto const m    = tiltedMaxwellian();
    auto const back = toMoments(toSums(m));
    EXPECT_NEAR(m.n, back.n, 1e-14);
    for (std::size_t a = 0; a < 3; ++a)
        EXPECT_NEAR(m.U[a], back.U[a], 1e-14);
    for (std::size_t k = 0; k < 6; ++k)
        EXPECT_NEAR(m.P[k], back.P[k], 1e-14);
}

TEST(DaughtonSums, addingParticlesGivesTheirMoments)
{
    // two particles of weight 0.5: n = 1, U = mean, P = n * variance (biased, no N/(N-1))
    Sums s;
    s.add(0.5, {1., 2., 3.});
    s.add(0.5, {3., 2., -1.});
    auto const m = toMoments(s);
    EXPECT_DOUBLE_EQ(1., m.n);
    EXPECT_DOUBLE_EQ(2., m.U[0]);
    EXPECT_DOUBLE_EQ(2., m.U[1]);
    EXPECT_DOUBLE_EQ(1., m.U[2]);
    EXPECT_DOUBLE_EQ(1., m.P[pairIndex(0, 0)]);
    EXPECT_DOUBLE_EQ(0., m.P[pairIndex(1, 1)]);
    EXPECT_DOUBLE_EQ(4., m.P[pairIndex(2, 2)]);
    EXPECT_DOUBLE_EQ(-2., m.P[pairIndex(0, 2)]);
}

TEST(DaughtonSums, anEmptyNodeHasNoVelocityAndNoPressure)
{
    auto const m = toMoments(Sums{});
    EXPECT_EQ(0., m.n);
    for (auto const u : m.U)
        EXPECT_EQ(0., u);
    for (auto const p : m.P)
        EXPECT_EQ(0., p);
}

TEST(DaughtonSums, maxwellianSumsHaveTheGivenDensityVelocityAndThermalVelocity)
{
    auto const m = toMoments(maxwellianSums(2., {0.5, 0., -1.}, {1., 0.3, 2.}));
    EXPECT_DOUBLE_EQ(2., m.n);
    EXPECT_DOUBLE_EQ(0.5, m.U[0]);
    EXPECT_DOUBLE_EQ(-1., m.U[2]);
    EXPECT_NEAR(2. * 1., m.P[pairIndex(0, 0)], 1e-14); // P / n = vth^2
    EXPECT_NEAR(2. * 0.09, m.P[pairIndex(1, 1)], 1e-14);
    EXPECT_NEAR(2. * 4., m.P[pairIndex(2, 2)], 1e-14);
    EXPECT_EQ(0., m.P[pairIndex(0, 1)]);
}

TEST(DaughtonSums, safeFloorsTheDensityAndTheDiagonalPressure)
{
    Moments m;
    auto const s = safe(m);
    EXPECT_GT(s.n, 0.);
    for (std::size_t a = 0; a < 3; ++a)
        EXPECT_GT(s.P[pairIndex(a, a)], 0.);
}


// ---------------------------------------------------------------- usable (2026-12-01)

TEST(DaughtonUsable, aFullMaxwellianIsUsable)
{
    EXPECT_TRUE(usable(tiltedMaxwellian(), 1e-6));
    EXPECT_TRUE(usable(toMoments(maxwellianSums(0.3, {0., 0., 0.}, {0.6, 0.6, 0.6})), 1e-6));
}

TEST(DaughtonUsable, anEmptyNodeOrANegligibleDensityIsNot)
{
    EXPECT_FALSE(usable(toMoments(Sums{}), 1e-6));
    auto const tiny = toMoments(maxwellianSums(1e-9, {0., 0., 0.}, {0.6, 0.6, 0.6}));
    EXPECT_FALSE(usable(tiny, 1e-6));
}

TEST(DaughtonUsable, aValueThatIsNotFiniteIsNot)
{
    auto m = tiltedMaxwellian();
    m.U[1] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(usable(m, 1e-6));
    m      = tiltedMaxwellian();
    m.P[4] = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(usable(m, 1e-6));
}

TEST(DaughtonUsable, aNegativeOrZeroVarianceIsNot)
{
    auto m                 = tiltedMaxwellian();
    m.P[pairIndex(2, 2)]   = -1e-3; // round-off of S2 - S1 S1 / S0
    EXPECT_FALSE(usable(m, 1e-6));
    m                      = tiltedMaxwellian();
    m.P[pairIndex(1, 1)]   = 0.;
    EXPECT_FALSE(usable(m, 1e-6));
}

TEST(DaughtonUsable, twoParticlesGiveASingularCovarianceThatIsNot)
{
    // the case that stopped the Daughton 2006 run: two particles span one direction only
    Sums s;
    s.add(0.04, {0.3, -0.5, 0.9});
    s.add(0.04, {-0.2, 0.4, 0.7});
    auto const m = toMoments(s);
    EXPECT_GT(m.n, 1e-6);
    EXPECT_FALSE(usable(m, 1e-6));

    // and why: drawn from as it is (after safe), the tangents are far outside the particles'
    // velocities (the covariance's inverse multiplies round-off)
    auto const v = crossingVelocity(safe(m), 0, 1., 0.7, 1.3, -0.8);
    bool const absurd = !std::isfinite(v[1]) or !std::isfinite(v[2]) or std::abs(v[1]) > 10.
                        or std::abs(v[2]) > 10.;
    // not asserted: round-off decides how bad it is; printed to see it
    std::cout << "two-particle draw: " << v[0] << " " << v[1] << " " << v[2]
              << (absurd ? " (absurd)" : "") << "\n";
}

TEST(DaughtonUsable, manyParticlesOfAMaxwellianAreUsable)
{
    std::mt19937_64 rng{7};
    std::normal_distribution<double> g;
    Sums s;
    for (int i = 0; i < 50; ++i)
        s.add(0.04, {0.6 * g(rng), 0.6 * g(rng) + 0.9, 0.6 * g(rng)});
    EXPECT_TRUE(usable(toMoments(s), 1e-6));
}


// ---------------------------------------------------------------- filters

TEST(DaughtonFilters, box9WeightsAddUpToOne)
{
    Sums one;
    one.s0 = 1.;
    one.s1 = {1., 1., 1.};
    // 9 points: 3 along the face, each a blend of node 1 and node 2
    auto const blended = normalBlend(one, one);
    auto const box9    = faceSmooth(blended, blended, blended);
    expectSumsNear(one, box9, 1e-15);
}

TEST(DaughtonFilters, normalBlendIsThreeQuartersNode1)
{
    Sums n1, n2;
    n1.s0 = 1.;
    n2.s0 = 5.;
    EXPECT_DOUBLE_EQ(0.75 * 1. + 0.25 * 5., normalBlend(n1, n2).s0);
}

TEST(DaughtonFilters, relaxFractionLimits)
{
    EXPECT_EQ(1., relaxFraction(0.1, 0.));                                       // no memory
    EXPECT_EQ(0., relaxFraction(0.1, std::numeric_limits<double>::infinity())); // held
    EXPECT_NEAR(1. - std::exp(-0.1 / 3.), relaxFraction(0.1, 3.), 1e-16);
}

TEST(DaughtonFilters, relaxOverManyStepsForgetsTheStartWithMemoryTau)
{
    // a measured value held constant: the state goes from 0 to 1 as 1 - exp(-t / tau)
    double const dt = 0.01, tau = 3.;
    Sums state, measured;
    measured.s0  = 1.;
    double const R = relaxFraction(dt, tau);
    int const steps = 300; // t = 3 = tau
    for (int i = 0; i < steps; ++i)
        state = relax(state, measured, R);
    EXPECT_NEAR(1. - std::exp(-1.), state.s0, 1e-12);
}



// ---------------------------------------------------------------- special functions

TEST(DaughtonSpecial, erfcxIsContinuousWhereItChangesFormula)
{
    double const below = erfcx(std::nextafter(25., 0.));
    double const above = erfcx(25.);
    EXPECT_NEAR(below, above, 1e-12 * above);
}

TEST(DaughtonSpecial, logQMatchesTheDirectFormula)
{
    for (double const a : {-1.5, 0., 0.7, 3.})
        for (double z = -2.; z <= 5.; z += 0.25)
        {
            if (z < 0. and a <= 0.)
                continue; // y = z + a < 0: not a case of the sampler
            double const q = 0.5 * std::exp(-z * z) + 0.5 * std::sqrt(M_PI) * a * std::erfc(z);
            if (q <= 1e-300)
                continue;
            EXPECT_NEAR(std::log(q), logQ(z, a), 1e-10 * std::max(1., std::abs(std::log(q))))
                << "z " << z << " a " << a;
        }
}

TEST(DaughtonSpecial, logQHasNoUnderflowFarInTheTail)
{
    // exp(-z^2) underflows at z = 40, log Q does not
    EXPECT_TRUE(std::isfinite(logQ(40., -2.)));
    EXPECT_NEAR(-1600., logQ(40., 0.), 1.);
}


// ---------------------------------------------------------------- Eq. 7

TEST(DaughtonFlux, atRestIsTheThermalFlux)
{
    // Gamma = n vth / sqrt(2 pi), with Vt = sqrt(2) vth
    double const n = 2., vth = 0.7;
    EXPECT_NEAR(n * vth / std::sqrt(2. * M_PI), inwardFlux(n, 0., std::sqrt(2.) * vth), 1e-14);
}

TEST(DaughtonFlux, aFastInwardDriftGivesNTimesTheDrift)
{
    EXPECT_NEAR(1.5 * 8., inwardFlux(1.5, 8., 1.), 1e-10);
}

TEST(DaughtonFlux, matchesTheIntegralOfTheInwardHalf)
{
    // Gamma = integral over v > 0 of v f(v), f a 1D Maxwellian of density n, drift U, Vt
    double const n = 1.2, Vt = 0.9;
    for (double const U : {-2., -0.5, 0., 0.3, 1.5})
    {
        auto const vf = [&](double v) {
            return v * n / (std::sqrt(M_PI) * Vt) * std::exp(-(v - U) * (v - U) / (Vt * Vt));
        };
        double const exact = simpson(vf, 0., std::max(U, 0.) + 15. * Vt);
        EXPECT_NEAR(exact, inwardFlux(n, U, Vt), 1e-9 * std::max(exact, 1e-6)) << "U " << U;
    }
}


// ---------------------------------------------------------------- Eq. 9

TEST(DaughtonSpeed, solvesTheTailMassEquation)
{
    // Q(y) / Q(0) = 1 - u for the speed y Vt it returns
    for (double const Uin : {-1.5, 0., 0.8, 4.})
        for (double const u : {0., 0.01, 0.3, 0.5, 0.9, 0.999999})
        {
            double const Vt = 1.3, a = Uin / Vt;
            double const y  = inwardSpeed(Uin, Vt, u) / Vt;
            EXPECT_NEAR(std::log1p(-u), logQ(y - a, a) - logQ(-a, a), 1e-10)
                << "Uin " << Uin << " u " << u;
            EXPECT_GE(y, 0.);
        }
}

TEST(DaughtonSpeed, growsWithU)
{
    double previous = -1.;
    for (int k = 0; k < 100; ++k)
    {
        double const s = inwardSpeed(0.4, 1., (k + 0.5) / 100.);
        EXPECT_GT(s, previous);
        previous = s;
    }
}

TEST(DaughtonSpeed, meanSpeedIsTheFluxWeightedMean)
{
    // E[speed] = integral of v^2 f over v > 0 / integral of v f over v > 0, estimated with a grid
    // of u (no random numbers): error ~ 1 / N^2
    double const Vt = 1.1;
    for (double const Uin : {-1., 0., 0.6, 3.})
    {
        auto const w1 = [&](double v) { return v * std::exp(-(v - Uin) * (v - Uin) / (Vt * Vt)); };
        auto const w2 = [&](double v) { return v * w1(v); };
        double const hi    = std::max(Uin, 0.) + 15. * Vt;
        double const exact = simpson(w2, 0., hi) / simpson(w1, 0., hi);

        int const N = 20000;
        double mean = 0.;
        for (int k = 0; k < N; ++k)
            mean += inwardSpeed(Uin, Vt, (k + 0.5) / N);
        mean /= N;
        EXPECT_NEAR(exact, mean, 2e-4 * exact) << "Uin " << Uin;
    }
}

TEST(DaughtonSpeed, aHugeDriftDoesNotHang)
{
    // Hybrid-VPIC's bracket [0, 100 vth] loops for ever there; here the bracket follows the drift
    double const s = inwardSpeed(500., 1., 0.5);
    EXPECT_NEAR(500., s, 2.);
}


// ---------------------------------------------------------------- Eqs. 11, 13

TEST(DaughtonVelocity, theNormalComponentPointsInwardOnEveryFace)
{
    auto const m = safe(tiltedMaxwellian());
    for (std::size_t normal = 0; normal < 3; ++normal)
        for (double const inward : {1., -1.})
            for (double const u : {0., 0.2, 0.7, 0.99})
            {
                auto const v = crossingVelocity(m, normal, inward, u, 0.3, -0.4);
                EXPECT_GE(inward * v[normal], 0.) << normal << " " << inward;
            }
}

TEST(DaughtonVelocity, tangentsFollowTheConditionalMaxwellianOnEveryFace)
{
    // E[v_t | v_n] is linear in v_n with slope C_tn / C_nn whatever the law of v_n (here the
    // flux-weighted one): regress the samples, compare slopes and the leftover variances
    auto const m = safe(tiltedMaxwellian());
    std::mt19937_64 gen{20261130};
    std::uniform_real_distribution<double> uni{0., 1.};
    std::normal_distribution<double> gauss{0., 1.};
    int const N = 200000;

    for (std::size_t normal = 0; normal < 3; ++normal)
    {
        std::size_t const t1 = (normal + 1) % 3, t2 = (normal + 2) % 3;
        std::vector<std::array<double, 3>> vs(N);
        for (auto& v : vs)
        {
            double const u = uni(gen), z1 = gauss(gen), z2 = gauss(gen);
            v              = crossingVelocity(m, normal, 1., u, z1, z2);
        }
        // sample means and covariances
        std::array<double, 3> mean{};
        for (auto const& v : vs)
            for (std::size_t a = 0; a < 3; ++a)
                mean[a] += v[a] / N;
        auto const sampleCov = [&](std::size_t a, std::size_t b) {
            double c = 0.;
            for (auto const& v : vs)
                c += (v[a] - mean[a]) * (v[b] - mean[b]);
            return c / N;
        };
        double const snn = sampleCov(normal, normal), sn1 = sampleCov(normal, t1);
        double const s11 = sampleCov(t1, t1), sn2 = sampleCov(normal, t2);
        double const s12 = sampleCov(t1, t2), s22 = sampleCov(t2, t2);

        // t1 on the normal
        double const cnn = cov(m, normal, normal), cn1 = cov(m, normal, t1);
        double const c11 = cov(m, t1, t1), cn2 = cov(m, normal, t2);
        double const c12 = cov(m, t1, t2), c22 = cov(m, t2, t2);
        EXPECT_NEAR(cn1 / cnn, sn1 / snn, 0.01) << "normal " << normal;
        EXPECT_NEAR(c11 - cn1 * cn1 / cnn, s11 - sn1 * sn1 / snn, 0.01) << "normal " << normal;
        EXPECT_NEAR(m.U[t1] + (mean[normal] - m.U[normal]) * cn1 / cnn, mean[t1], 0.01);

        // t2 on (normal, t1): coefficients of the multiple regression
        double const detS = snn * s11 - sn1 * sn1;
        double const kn   = (s11 * sn2 - sn1 * s12) / detS;
        double const k1   = (snn * s12 - sn1 * sn2) / detS;
        double const detC = cnn * c11 - cn1 * cn1;
        EXPECT_NEAR((c11 * cn2 - cn1 * c12) / detC, kn, 0.01) << "normal " << normal;
        EXPECT_NEAR((cnn * c12 - cn1 * cn2) / detC, k1, 0.01) << "normal " << normal;
        double const exactVar2  = c22 - (cn2 * (c11 * cn2 - cn1 * c12) + c12 * (cnn * c12 - cn1 * cn2)) / detC;
        double const sampleVar2 = s22 - (sn2 * kn + s12 * k1);
        EXPECT_NEAR(exactVar2, sampleVar2, 0.01) << "normal " << normal;
    }
}

TEST(DaughtonVelocity, anIsotropicMaxwellianGivesIndependentTangents)
{
    Moments m;
    m.n = 1.;
    m.U = {0., 0.5, -0.5};
    for (std::size_t a = 0; a < 3; ++a)
        m.P[pairIndex(a, a)] = 0.25; // vth = 0.5
    // z1 = z2 = 0: the tangents are the drift, whatever the normal speed
    auto const v = crossingVelocity(m, 0, 1., 0.9, 0., 0.);
    EXPECT_DOUBLE_EQ(0.5, v[1]);
    EXPECT_DOUBLE_EQ(-0.5, v[2]);
    auto const w = crossingVelocity(m, 0, 1., 0.9, 2., 0.);
    EXPECT_NEAR(0.5 + 2. * 0.5, w[1], 1e-15);
}


TEST(DaughtonVelocity, theGhostLayerDrawHasTheFullPressureTensor)
{
    auto const m = safe(tiltedMaxwellian());
    std::mt19937_64 gen{7};
    std::normal_distribution<double> gauss{0., 1.};
    int const N = 200000;
    for (std::size_t normal = 0; normal < 3; ++normal)
    {
        std::array<double, 3> mean{};
        std::array<double, 6> second{};
        for (int i = 0; i < N; ++i)
        {
            double const zn = gauss(gen), z1 = gauss(gen), z2 = gauss(gen);
            auto const v    = maxwellianVelocity(m, normal, zn, z1, z2);
            for (std::size_t a = 0; a < 3; ++a)
            {
                mean[a] += v[a] / N;
                for (std::size_t b = a; b < 3; ++b)
                    second[pairIndex(a, b)] += v[a] * v[b] / N;
            }
        }
        for (std::size_t a = 0; a < 3; ++a)
        {
            EXPECT_NEAR(m.U[a], mean[a], 0.01) << "normal " << normal;
            for (std::size_t b = a; b < 3; ++b)
                EXPECT_NEAR(cov(m, a, b), second[pairIndex(a, b)] - mean[a] * mean[b], 0.01)
                    << "normal " << normal << " (" << a << ", " << b << ")";
        }
    }
}


// ---------------------------------------------------------------- Eq. 8

TEST(DaughtonCount, expectedCountOfTheThermalFluxAtRest)
{
    // n = 1, ppc = 100 (w = 0.01), vth = 1, dt = 0.1, dx = 0.5:
    // Gamma = 1/sqrt(2 pi) = 0.399, count = 0.399 * 0.1 / (0.01 * 0.5) = 7.98
    double const flux = inwardFlux(1., 0., std::sqrt(2.));
    EXPECT_NEAR(1. / std::sqrt(2. * M_PI) * 0.1 / (0.01 * 0.5), expectedCount(flux, 0.1, 0.5, 0.01),
                1e-12);
}

TEST(DaughtonCount, theCounterLosesNothingOverManySteps)
{
    InjectionCounter counter;
    std::uint64_t total = 0;
    int const steps     = 1000;
    for (int i = 0; i < steps; ++i)
    {
        auto const k = counter.take(0.37);
        EXPECT_LE(k, 1u);
        total += k;
    }
    // 370 expected: floor(370 - rounding) or 370, and the rest is in the remainder
    EXPECT_NEAR(0.37 * steps, total + counter.remainder, 1e-9);
    EXPECT_GE(counter.remainder, 0.);
    EXPECT_LT(counter.remainder, 1.);
}

TEST(DaughtonCount, aLargeCountComesOutWholeAtOnce)
{
    InjectionCounter counter;
    EXPECT_EQ(7u, counter.take(7.98));
    EXPECT_NEAR(0.98, counter.remainder, 1e-12);
    EXPECT_EQ(8u, counter.take(7.98)); // 0.98 + 7.98 = 8.96
}

TEST(DaughtonCount, aNegativeExpectationTakesNothing)
{
    InjectionCounter counter;
    EXPECT_EQ(0u, counter.take(-1.));
    EXPECT_EQ(0., counter.remainder);
}


// ---------------------------------------------------------------- entry b)

TEST(DaughtonEntry, theStartIsOutsideAndOnePushLandsAFractionRInside)
{
    // x-lower face at x = 0, inward = +x
    std::array<double, 2> const crossing{0., 3.2};
    std::array<double, 3> const v{2., -1., 0.5};
    double const dt = 0.1;
    for (double const r : {0., 0.25, 0.9})
    {
        auto const start = startPosition<2>(crossing, v, r, dt);
        EXPECT_LE(start[0], 0.); // outside (on the face when r = 1)
        // a straight push of dt
        std::array<double, 2> const end{start[0] + v[0] * dt, start[1] + v[1] * dt};
        EXPECT_NEAR(v[0] * r * dt, end[0], 1e-15);
        EXPECT_NEAR(crossing[1] + v[1] * r * dt, end[1], 1e-15);
    }
}

TEST(DaughtonEntry, theStartIsOutsideOnAnUpperFaceToo)
{
    // y-upper face at y = 4, inward = -y
    std::array<double, 2> const crossing{1.5, 4.};
    std::array<double, 3> const v{0.3, -1.2, 0.};
    auto const start = startPosition<2>(crossing, v, 0.4, 0.05);
    EXPECT_GT(start[1], 4.);
}

TEST(DaughtonEntry, hatOffsetIsTheOrder1ShapeAroundTheNode)
{
    // r1 + r2 - 1 on a grid of (r1, r2): in [-1, 1), mean 0, pdf the hat 1 - |s|
    int const N = 400;
    double mean = 0.;
    std::array<int, 4> bins{}; // [-1, -0.5), [-0.5, 0), [0, 0.5), [0.5, 1)
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
        {
            double const s = hatOffset((i + 0.5) / N, (j + 0.5) / N);
            EXPECT_GE(s, -1.);
            EXPECT_LT(s, 1.);
            mean += s;
            ++bins[std::min(3, static_cast<int>((s + 1.) / 0.5))];
        }
    EXPECT_NEAR(0., mean / (N * N), 1e-12);
    // the hat gives 1/8, 3/8, 3/8, 1/8
    EXPECT_NEAR(0.125, bins[0] / double(N * N), 0.005);
    EXPECT_NEAR(0.375, bins[1] / double(N * N), 0.005);
}


int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
