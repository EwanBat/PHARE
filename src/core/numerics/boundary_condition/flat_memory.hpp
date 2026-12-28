#ifndef PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_FLAT_MEMORY_HPP
#define PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_FLAT_MEMORY_HPP

#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace PHARE::core
{
/**
 * @brief What a boundary condition keeps between steps, as flat doubles, for the restart files.
 *
 * The same call writes or reads, so both follow the same order: archive(a, b, c). It takes
 * numbers (integers: exact below 2^53), optionals, arrays, vectors, deques, maps, pairs, and any
 * struct that lists its members in `void values(auto& archive) { archive(a, b); }`.
 */
template<bool reading>
class FlatMemory
{
public:
    FlatMemory() = default;
    explicit FlatMemory(std::vector<double> flat)
        : flat_{std::move(flat)}
    {
    }

    void operator()(auto&... values) { (one_(values), ...); }

    std::vector<double> const& flat() const { return flat_; }

    void throwIfNotAllRead() const
    {
        if (next_ != flat_.size())
            throw std::runtime_error("boundary memory: the restart file holds more than was read");
    }

private:
    template<typename T>
    void one_(T& value)
    {
        if constexpr (std::is_arithmetic_v<T>)
        {
            if constexpr (reading)
            {
                if (next_ == flat_.size())
                    throw std::runtime_error("boundary memory: the restart file holds too little");
                value = static_cast<T>(flat_[next_++]);
            }
            else
                flat_.push_back(static_cast<double>(value));
        }
        else if constexpr (requires { value.values(*this); })
            value.values(*this);
        else if constexpr (requires { value.has_value(); })
        {
            bool known = value.has_value();
            one_(known);
            if constexpr (reading)
                value = known ? T{std::in_place} : T{};
            if (known)
                one_(*value);
        }
        else if constexpr (requires { value.first; })
            (*this)(value.first, value.second);
        else if constexpr (requires { typename T::mapped_type; })
        {
            auto size = value.size();
            one_(size);
            if constexpr (reading)
            {
                value.clear();
                for (std::size_t i = 0; i < size; ++i)
                {
                    typename T::key_type key;
                    one_(key);
                    one_(value[key]);
                }
            }
            else
                for (auto& [key, mapped] : value)
                {
                    auto keyCopy = key;
                    (*this)(keyCopy, mapped);
                }
        }
        else
        {
            if constexpr (requires { value.resize(0); })
            {
                auto size = value.size();
                one_(size);
                value.resize(size);
            }
            for (auto& element : value)
                one_(element);
        }
    }

    std::vector<double> flat_;
    std::size_t next_ = 0;
};


//! the flat memory of @p owner, a class with `values(archive)`
std::vector<double> flatMemoryOf(auto& owner)
{
    FlatMemory<false> archive;
    owner.values(archive);
    return archive.flat();
}

//! give back to @p owner what flatMemoryOf took
void restoreFlatMemory(auto& owner, std::vector<double> flat)
{
    FlatMemory<true> archive{std::move(flat)};
    owner.values(archive);
    archive.throwIfNotAllRead();
}

} // namespace PHARE::core

#endif // PHARE_CORE_NUMERICS_BOUNDARY_CONDITION_FLAT_MEMORY_HPP
