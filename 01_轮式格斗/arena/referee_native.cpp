// Native loops on the same MuJoCo model and data as the Python referee.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <unordered_map>
#include <vector>

#include <mujoco/mujoco.h>

#define EXPORT extern "C" __declspec(dllexport)

static_assert(sizeof(mjtNum) == sizeof(double));

namespace {
decltype(&mj_ray) ray;
decltype(&mj_rayMesh) mesh_ray;
decltype(&mju_rayGeom) primitive_ray;
decltype(&mj_rnePostConstraint) constraint_loads;
decltype(&mj_objectAcceleration) object_acceleration;
decltype(&mj_objectVelocity) object_velocity;

using GeomIndex = std::ptrdiff_t;

struct Bounds {
    std::size_t count;
    const GeomIndex* geoms;
    const double* low;
    const double* high;
    const double* end_low;
    const double* end_high;
    const double* swept_low;
    const double* swept_high;
};

struct Box {
    double low[3];
    double high[3];
};

Box extent(const Bounds& bounds) {
    Box box;
    for (int axis = 0; axis < 3; ++axis) {
        box.low[axis] = bounds.swept_low[axis];
        box.high[axis] = bounds.swept_high[axis];
    }
    for (std::size_t i = 1; i < bounds.count; ++i) {
        for (int axis = 0; axis < 3; ++axis) {
            box.low[axis] = std::min(box.low[axis], bounds.swept_low[3*i + axis]);
            box.high[axis] = std::max(box.high[axis], bounds.swept_high[3*i + axis]);
        }
    }
    return box;
}

bool overlap(const double* low, const double* high, const double* other_low, const double* other_high) {
    for (int axis = 0; axis < 3; ++axis) {
        if (low[axis] > other_high[axis] || high[axis] < other_low[axis]) return false;
    }
    return true;
}

std::uint64_t pair_key(int first, int second) {
    return (std::uint64_t(std::uint32_t(first)) << 32) | std::uint32_t(second);
}

struct Family {
    std::uint64_t first_pair;
    bool keep;
};
}  // namespace

EXPORT int arena_mujoco_abi() { return mjVERSION_HEADER; }

EXPORT void arena_bind(void* mjray, void* mesh, void* primitive, void* rne, void* acceleration, void* velocity) {
    ray = reinterpret_cast<decltype(ray)>(mjray);
    mesh_ray = reinterpret_cast<decltype(mesh_ray)>(mesh);
    primitive_ray = reinterpret_cast<decltype(primitive_ray)>(primitive);
    constraint_loads = reinterpret_cast<decltype(constraint_loads)>(rne);
    object_acceleration = reinterpret_cast<decltype(object_acceleration)>(acceleration);
    object_velocity = reinterpret_cast<decltype(object_velocity)>(velocity);
}

EXPORT void arena_scan(const mjModel* model, const mjData* data, const double* origin,
                       const double* directions, const mjtByte* groups, std::size_t count,
                       double limit, int* hit, double* distances) {
    for (std::size_t i = 0; i < count; ++i) {
        const double distance = ray(model, data, origin, directions + 3*i, groups, 1, -1, hit);
        distances[i] = 0. <= distance && distance <= limit && *hit >= 0
                       ? distance : std::numeric_limits<double>::infinity();
    }
}

EXPORT int arena_face_visible(const mjModel* model, const mjData* data, const double* origin,
                             const double* directions, const mjtByte* groups, std::size_t count,
                             int target, int* hit) {
    for (std::size_t i = 0; i < count; ++i) {
        const double distance = ray(model, data, origin, directions + 3*i, groups, 1, -1, hit);
        if (!(distance >= 0.) || *hit != target) {
            return 0;
        }
    }
    return count > 0;
}

EXPORT int arena_adc(const mjModel* model, const mjData* data, const double* origin,
                     const double* aim, const double* side, const mjtByte* groups,
                     const double* pattern, std::size_t count, double limit,
                     int* hit, double* value) {
    double best = std::numeric_limits<double>::infinity();
    value[0] = limit;
    value[1] = 1.;
    int hit_geom = -1;
    for (std::size_t i = 0; i < count; ++i) {
        const double* sample = pattern + 3*i;
        double direction[3];
        for (int axis = 0; axis < 3; ++axis) direction[axis] = aim[axis]*sample[0] + side[axis]*sample[1];
        const double distance = ray(model, data, origin, direction, groups, 1, -1, hit);
        const double score = distance / sample[2];
        if (0. <= distance && distance <= limit && score < best) {
            best = score;
            value[0] = distance;
            value[1] = sample[2];
            hit_geom = *hit;
        }
    }
    return hit_geom;
}

EXPORT void arena_mount_owners(const mjModel* model, const mjData* data, const int* nearby,
                               std::size_t columns, const double* starts, const double* directions,
                               const std::uint8_t* possible, std::size_t rows, double length,
                               int* owners, double* distances) {
    for (std::size_t i = 0; i < rows; ++i) {
        const double* start = starts + 3*i;
        const double* direction = directions + 3*i;
        int owner = -1;
        double nearest = length;
        for (std::size_t j = 0; j < columns; ++j) {
            if (!possible[i*columns+j]) continue;
            const int g = nearby[j];
            const int shape = model->geom_type[g];
            const double distance = shape == mjGEOM_MESH ? mesh_ray(model, data, g, start, direction)
                 : primitive_ray(data->geom_xpos+3*g, data->geom_xmat+9*g, model->geom_size+3*g,
                                 start, direction, shape);
            if (0. <= distance && distance <= nearest && (owner < 0 || distance < nearest - 1e-10)) {
                owner = g;
                nearest = distance;
            }
        }
        owners[i] = owner;
        distances[i] = nearest;
    }
}

EXPORT void arena_mount_motion(const mjModel* model, mjData* data, const int* geoms, const int* rows,
                               std::size_t count, double* acceleration, double* velocity) {
    constraint_loads(model, data);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t offset = 6 * std::size_t(rows[i]);
        object_acceleration(model, data, mjOBJ_GEOM, geoms[i], acceleration + offset, 1);
        object_velocity(model, data, mjOBJ_GEOM, geoms[i], velocity + offset, 1);
    }
}

EXPORT int arena_tune(mjData* data, const std::int8_t* teams, double time, double* overlap_depth) {
    *overlap_depth = 0.;
    bool changed = false;
    for (int i = 0; i < data->ncon; ++i) {
        mjContact& contact = data->contact[i];
        const int a = contact.geom[0], b = contact.geom[1];
        if (contact.exclude || a < 0 || b < 0 || teams[a] * teams[b] != -1) continue;
        *overlap_depth = std::max(*overlap_depth, -contact.dist);
        if (contact.solref[0] > time) {
            contact.solref[0] = time;
            changed = true;
        }
    }
    return changed;
}

EXPORT int arena_prepare_tires(mjData* data, const std::uint8_t* tires, const std::uint8_t* entity,
                                int off_field, double friction, double alignment, int* candidates, int* changed) {
    int count = 0;
    *changed = 0;
    for (int i = 0; i < data->ncon; ++i) {
        mjContact& contact = data->contact[i];
        const int first = contact.geom[0], second = contact.geom[1];
        if (contact.exclude || first < 0 || second < 0) continue;
        if ((entity[first] | entity[second]) & off_field) {
            contact.exclude = 1;
            contact.efc_address = -1;
            *changed = 1;
            continue;
        }
        if (!(tires[first] || tires[second]) || std::max(contact.friction[0], contact.friction[1]) <= friction) continue;
        bool axial = false;
        bool uncertain = false;
        for (const int tire : {first, second}) {
            if (!tires[tire]) continue;
            const double* axes = data->geom_xmat + 9*tire;
            const double x = contact.frame[0]*axes[2], y = contact.frame[1]*axes[5], z = contact.frame[2]*axes[8];
            const double score = std::abs((x + y) + z);
            // Keep NumPy's original dot-product comparison at the boundary,
            // independent of how the library accumulates the three terms.
            const double margin = 1e-12 * std::max(1., std::abs(x) + std::abs(y) + std::abs(z));
            axial |= score > alignment + margin;
            uncertain |= !std::isfinite(score) || std::abs(score - alignment) <= margin;
        }
        if (axial) {
            contact.friction[0] = std::min(contact.friction[0], friction);
            contact.friction[1] = std::min(contact.friction[1], friction);
            *changed = 1;
        } else if (uncertain) {
            candidates[count++] = i;
        }
    }
    return count;
}

EXPORT int arena_surface_indices(const mjData* data, const int* links, const std::uint8_t* vehicle_link,
                                 int* indices) {
    // Single-part, non-vehicle manifolds cannot lose any contact here.
    // Keep both the first-entry test and all multi-part groups in original order.
    if (!data->ncon) return 0;
    try {
        thread_local std::unordered_map<std::uint64_t, Family> families;
        thread_local std::vector<std::uint64_t> membership;
        families.clear();
        membership.resize(data->ncon);
        const auto invalid = std::numeric_limits<std::uint64_t>::max();
        for (int i = 0; i < data->ncon; ++i) {
            const mjContact& contact = data->contact[i];
            int first = contact.geom[0], second = contact.geom[1];
            if (contact.exclude || first < 0 || second < 0) {
                membership[i] = invalid;
                continue;
            }
            int a = links[first], b = links[second];
            if (a > b) {
                std::swap(a, b);
                std::swap(first, second);
            }
            const auto group = pair_key(a, b);
            membership[i] = group;
            const auto pair = pair_key(first, second);
            const bool has_entry_test = a != b && vehicle_link[a] && vehicle_link[b];
            auto [entry, added] = families.try_emplace(group, Family{pair, has_entry_test});
            if (!added && entry->second.first_pair != pair) entry->second.keep = true;
        }
        int count = 0;
        for (int i = 0; i < data->ncon; ++i) {
            const auto group = membership[i];
            if (group != invalid && families.find(group)->second.keep) indices[count++] = i;
        }
        return count;
    } catch (const std::bad_alloc&) {
        return -1;
    }
}

EXPORT std::ptrdiff_t arena_pairs(const mjModel* model, const Bounds* a, const Bounds* b,
                                  const double* curvature, double tolerance, const int** result) {
    if (!a->count || !b->count) return 0;
    try {
        thread_local std::vector<int> pairs;
        thread_local std::vector<std::size_t> nearby_b;
        pairs.clear();
        nearby_b.clear();
        const Box first = extent(*a), second = extent(*b);
        for (std::size_t j = 0; j < b->count; ++j) {
            if (overlap(b->swept_low + 3*j, b->swept_high + 3*j, first.low, first.high)) nearby_b.push_back(j);
        }
        for (std::size_t i = 0; i < a->count; ++i) {
            const std::size_t u = 3*i;
            if (!overlap(a->swept_low + u, a->swept_high + u, second.low, second.high)) continue;
            const int g = int(a->geoms[i]);
            for (const std::size_t j : nearby_b) {
                const std::size_t v = 3*j;
                if (!overlap(a->swept_low + u, a->swept_high + u, b->swept_low + v, b->swept_high + v)) continue;
                const int h = int(b->geoms[j]);
                if (!((model->geom_contype[g] & model->geom_conaffinity[h]) |
                      (model->geom_contype[h] & model->geom_conaffinity[g]))) continue;
                const double padding = (curvature[g] + curvature[h]) + tolerance;
                bool separated = false;
                for (int k = 0; k < 3; ++k) {
                    if (std::min(b->low[v+k] - a->high[u+k], b->end_low[v+k] - a->end_high[u+k]) > padding ||
                        std::min(a->low[u+k] - b->high[v+k], a->end_low[u+k] - b->end_high[v+k]) > padding) {
                        separated = true;
                        break;
                    }
                }
                if (!separated) {
                    pairs.push_back(g);
                    pairs.push_back(h);
                }
            }
        }
        *result = pairs.data();
        return std::ptrdiff_t(pairs.size()/2);
    } catch (const std::bad_alloc&) {
        return -1;
    }
}
