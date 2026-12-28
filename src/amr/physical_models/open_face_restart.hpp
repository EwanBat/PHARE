#ifndef PHARE_AMR_PHYSICAL_MODELS_OPEN_FACE_RESTART_HPP
#define PHARE_AMR_PHYSICAL_MODELS_OPEN_FACE_RESTART_HPP

#include "amr/samrai.hpp"

#include "core/boundary/boundary_defs.hpp"
#include "core/numerics/boundary_condition/flat_memory.hpp"
#include "core/numerics/boundary_condition/particle_boundary_condition_open.hpp"

#include <SAMRAI/tbox/Serializable.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace PHARE::solver
{
/**
 * @brief Writes what the open faces keep between steps in the restart files, and reads it back:
 * the inside histories of each face and the counters of its particle conditions.
 *
 * SAMRAI's restart files are per rank and a restart runs on as many ranks, so each rank keeps
 * its own part. To build while the restart file is open (HierarchyRestarter).
 */
template<typename BoundaryManagerT>
class OpenFaceRestart : public SAMRAI::tbox::Serializable
{
    using particle_condition_type = BoundaryManagerT::boundary_type::particle_condition_type;
    using open_condition_type
        = core::ParticleBoundaryConditionOpen<typename particle_condition_type::particle_array_type,
                                              typename particle_condition_type::field_type,
                                              typename particle_condition_type::grid_layout_type>;

    static inline std::string const itemName_{"open_faces"};

public:
    OpenFaceRestart(std::shared_ptr<BoundaryManagerT> boundaryManager,
                    std::vector<core::ParticleBoundaryInfo> const& populations)
        : boundaryManager_{std::move(boundaryManager)}
    {
        for (auto const& population : populations)
            populationNames_.push_back(population.name);

        bool hasOpenFace = false;
        forEachOpenFace_([&](auto const&, auto&) { hasOpenFace = true; });
        if (!hasOpenFace)
            return;

        auto* const manager = SamraiLifeCycle::getRestartManager();
        if (manager->isFromRestart())
            read_(*manager->getRootDatabase());
        manager->registerRestartItem(itemName_, this);
        isRegistered_ = true;
    }

    ~OpenFaceRestart() override
    {
        if (isRegistered_)
            SamraiLifeCycle::getRestartManager()->unregisterRestartItem(itemName_);
    }

    OpenFaceRestart(OpenFaceRestart const&)            = delete;
    OpenFaceRestart& operator=(OpenFaceRestart const&) = delete;

    void putToRestart(std::shared_ptr<SAMRAI::tbox::Database> const& database) const override
    {
        forEachMemory_([&](std::string const& key, auto& owner) {
            database->putDoubleVector(key, core::flatMemoryOf(owner));
        });
    }

private:
    void read_(SAMRAI::tbox::Database& root)
    {
        if (!root.isDatabase(itemName_))
            throw std::runtime_error("open face: the restart files do not hold the memory of the "
                                     "open faces (written by an older version, or without them)");
        auto const database = root.getDatabase(itemName_);
        forEachMemory_([&](std::string const& key, auto& owner) {
            core::restoreFlatMemory(owner, database->getDoubleVector(key));
        });
    }

    void forEachOpenFace_(auto&& fn) const
    {
        for (int face = 0; face < 2 * static_cast<int>(particle_condition_type::dimension); ++face)
            if (auto* boundary
                = boundaryManager_->getBoundary(static_cast<core::BoundaryLocation>(face)))
                if (boundary->openFaceState())
                    fn("face_" + std::to_string(face), *boundary);
    }

    void forEachMemory_(auto&& fn) const
    {
        forEachOpenFace_([&](std::string const& face, auto& boundary) {
            fn(face + "_history", *boundary.openFaceState());
            for (auto const& name : populationNames_)
                fn(face + "_" + name, openConditionOf_(boundary, name));
        });
    }

    static auto& openConditionOf_(auto& boundary, std::string const& population)
    {
        auto const condition = std::dynamic_pointer_cast<open_condition_type>(
            boundary.getParticleCondition(population));
        if (!condition)
            throw std::runtime_error("open face: no particle condition for " + population);
        return *condition; // owned by the boundary
    }

    std::shared_ptr<BoundaryManagerT> boundaryManager_;
    std::vector<std::string> populationNames_;
    bool isRegistered_ = false;
};

} // namespace PHARE::solver

#endif // PHARE_AMR_PHYSICAL_MODELS_OPEN_FACE_RESTART_HPP
