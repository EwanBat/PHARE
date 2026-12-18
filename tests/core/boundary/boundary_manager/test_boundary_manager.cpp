#include "core/boundary/boundary_manager.hpp"
#include "core/models/quantities/mhd_quantities.hpp"

#include "initializer/data_provider.hpp"

#include "phare_core.hpp"
#include "simulator/simulator_def.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <string>

using namespace PHARE::core;

constexpr std::size_t dimension    = 3;
constexpr std::size_t NUM_3D_EDGES = 12;
constexpr std::size_t NUM_3D_NODES = 8;
constexpr PHARE::SimOpts opts{.dimension           = dimension,
                              .interp_order        = 1,
                              .reconstruction_type = PHARE::MHDOpts::ReconstructionType::Constant,
                              .slope_limiter_type  = PHARE::MHDOpts::SlopeLimiterType::None,
                              .riemann_solver_type = PHARE::MHDOpts::RiemannSolverType::Rusanov};
constexpr std::size_t rank   = 1;
using types                  = PHARE::core::PHARE_Types<opts>::MHD;
using grid_type              = types::Grid_t;
using field_type             = types::Field_t;
using grid_layout_type       = types::GridLayout_t;
using physical_quantity_type = MHDQuantity;
using boundary_type          = Boundary<grid_layout_type, field_type>;
using boundary_manager_type  = BoundaryManager<grid_layout_type, field_type>;

boundary_manager_type createBoundaryManager()
{
    PHARE::initializer::PHAREDict dict;
    dict["xlower"]["type"] = static_cast<int>(BoundaryType::None);
    dict["xupper"]["type"] = static_cast<int>(BoundaryType::None);
    dict["ylower"]["type"] = static_cast<int>(BoundaryType::Reflective);
    dict["yupper"]["type"] = static_cast<int>(BoundaryType::Reflective);
    dict["zlower"]["type"] = static_cast<int>(BoundaryType::Open);
    dict["zupper"]["type"] = static_cast<int>(BoundaryType::Open);


    boundary_manager_type bm{dict, {}, {}};

    return bm;
}

TEST(BoundaryManager, hasPriorityPolicyByDirection)
{
    auto bm = createBoundaryManager();
    bm.setPriorityPolicy(boundary_manager_type::PriorityPolicy::ByDirection);

    for (std::size_t i = 0; i < NUM_3D_EDGES; ++i)
    {
        auto codim2loc            = static_cast<Codim2BoundaryLocation>(i);
        BoundaryLocation actual   = bm.getMasterBoundaryLocation(codim2loc);
        BoundaryLocation expected = getAdjacentBoundaryLocations(codim2loc)[1];
        EXPECT_EQ(actual, expected);
    }

    for (std::size_t i = 0; i < NUM_3D_NODES; ++i)
    {
        auto codim3loc            = static_cast<Codim3BoundaryLocation>(i);
        BoundaryLocation actual   = bm.getMasterBoundaryLocation(codim3loc);
        BoundaryLocation expected = getAdjacentBoundaryLocations(codim3loc)[2];
        EXPECT_EQ(actual, expected);
    }
}

TEST(BoundaryManager, hasPriorityPolicyByBoundaryTypes)
{
    auto bm = createBoundaryManager();
    bm.setPriorityPolicy(boundary_manager_type::PriorityPolicy::ByBoundaryType);

    for (std::size_t i = 0; i < NUM_3D_EDGES; ++i)
    {
        auto codim2loc                = static_cast<Codim2BoundaryLocation>(i);
        BoundaryLocation masterLoc    = bm.getMasterBoundaryLocation(codim2loc);
        boundary_type& masterBoundary = *(bm.getBoundary(masterLoc));
        std::array adjacentLocations  = getAdjacentBoundaryLocations(codim2loc);
        for (auto loc : adjacentLocations)
        {
            boundary_type& adjacentBoundary = *(bm.getBoundary(loc));
            EXPECT_TRUE(masterBoundary.getType() >= adjacentBoundary.getType());
        }
    }

    for (std::size_t i = 0; i < NUM_3D_NODES; ++i)
    {
        auto codim3loc                = static_cast<Codim3BoundaryLocation>(i);
        BoundaryLocation masterLoc    = bm.getMasterBoundaryLocation(codim3loc);
        boundary_type& masterBoundary = *(bm.getBoundary(masterLoc));
        std::array adjacentLocations  = getAdjacentBoundaryLocations(codim3loc);
        for (auto loc : adjacentLocations)
        {
            boundary_type& adjacentBoundary = *(bm.getBoundary(loc));
            EXPECT_TRUE(masterBoundary.getType() >= adjacentBoundary.getType());
        }
    }
}

TEST(BoundaryManager, hasPriorityPolicyInflowThenDirection)
{
    // inflow on x-lower (the lowest direction), outflow everywhere else
    PHARE::initializer::PHAREDict dict;
    for (auto const loc : {"xupper", "ylower", "yupper", "zlower", "zupper"})
        dict[loc]["type"] = static_cast<int>(BoundaryType::Outflow);
    auto& inflow            = dict["xlower"];
    inflow["type"]          = static_cast<int>(BoundaryType::SuperMagnetofastInflow);
    inflow["density"]       = 1.0;
    inflow["pressure"]      = 1.0;
    inflow["velocity"]["x"] = 2.0;
    inflow["velocity"]["y"] = 0.0;
    inflow["velocity"]["z"] = 0.0;
    inflow["B"]["x"]        = 1.0;
    inflow["B"]["y"]        = 0.0;
    inflow["B"]["z"]        = 0.0;

    boundary_manager_type bm{
        dict,
        {},
        {},
        {.gamma          = 5. / 3.,
         .priorityPolicy = boundary_manager_type::PriorityPolicy::InflowThenDirection}};

    for (std::size_t i = 0; i < NUM_3D_EDGES; ++i)
    {
        auto const codim2loc = static_cast<Codim2BoundaryLocation>(i);
        auto const adjacent  = getAdjacentBoundaryLocations(codim2loc);
        auto const touchesInflow
            = std::ranges::find(adjacent, BoundaryLocation::XLower) != adjacent.end();
        // the inflow owns its edges; the others keep the ByDirection master
        EXPECT_EQ(bm.getMasterBoundaryLocation(codim2loc),
                  touchesInflow ? BoundaryLocation::XLower : adjacent[1]);
    }
    for (std::size_t i = 0; i < NUM_3D_NODES; ++i)
    {
        auto const codim3loc = static_cast<Codim3BoundaryLocation>(i);
        auto const adjacent  = getAdjacentBoundaryLocations(codim3loc);
        auto const touchesInflow
            = std::ranges::find(adjacent, BoundaryLocation::XLower) != adjacent.end();
        EXPECT_EQ(bm.getMasterBoundaryLocation(codim3loc),
                  touchesInflow ? BoundaryLocation::XLower : adjacent[2]);
    }
}

// --- validatePhysicalBoundariesDeclared ---------------------------------------------------

namespace
{
// Build a grid sub-dict: per-direction periodicities from `periodicities`, and a
// boundaries entry per (location -> type) in `bcs`.
PHARE::initializer::PHAREDict
makeGridDict(std::array<bool, 3> const& periodicities,
             std::vector<std::pair<std::string, BoundaryType>> const& bcs)
{
    PHARE::initializer::PHAREDict grid;
    grid["periodicities"]["x"] = periodicities[0];
    grid["periodicities"]["y"] = periodicities[1];
    grid["periodicities"]["z"] = periodicities[2];
    for (auto const& [loc, type] : bcs)
        grid["domain_boundaries"][loc]["type"] = static_cast<int>(type);
    return grid;
}
} // namespace

TEST(ValidatePhysicalBoundaries, acceptsDeclaredPhysicalFaces)
{
    auto grid = makeGridDict({false, true, true},
                             {{"xlower", BoundaryType::Open}, {"xupper", BoundaryType::Open}});
    EXPECT_NO_THROW(validatePhysicalBoundariesDeclared<dimension>(grid));
}

TEST(ValidatePhysicalBoundaries, acceptsAllPeriodic)
{
    auto grid = makeGridDict({true, true, true}, {});
    EXPECT_NO_THROW(validatePhysicalBoundariesDeclared<dimension>(grid));
}

TEST(ValidatePhysicalBoundaries, throwsWhenPhysicalFaceMissing)
{
    // physical x, but only xlower declared -> xupper missing
    auto grid = makeGridDict({false, true, true}, {{"xlower", BoundaryType::Open}});
    EXPECT_THROW(validatePhysicalBoundariesDeclared<dimension>(grid), std::runtime_error);
}

TEST(ValidatePhysicalBoundaries, throwsWhenPhysicalFaceIsNone)
{
    auto grid = makeGridDict({false, true, true},
                             {{"xlower", BoundaryType::Open}, {"xupper", BoundaryType::None}});
    EXPECT_THROW(validatePhysicalBoundariesDeclared<dimension>(grid), std::runtime_error);
}

TEST(ValidatePhysicalBoundaries, noPeriodicityKeyIsSkipped)
{
    PHARE::initializer::PHAREDict grid; // minimal dict, no periodicities
    EXPECT_NO_THROW(validatePhysicalBoundariesDeclared<dimension>(grid));
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);

    return RUN_ALL_TESTS();
}
