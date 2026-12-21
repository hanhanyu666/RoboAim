#pragma once

#include "bot.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace low_profile {
constexpr double pi = 3.141592653589793;
constexpr double radians(double deg) { return deg * pi / 180.; }
using Point = std::array<double, 2>;

inline Point operator+(const Point& a, const Point& b) { return {a[0]+b[0], a[1]+b[1]}; }
inline Point operator-(const Point& a, const Point& b) { return {a[0]-b[0], a[1]-b[1]}; }
inline Point operator*(const Point& p, double k) { return {p[0]*k, p[1]*k}; }
inline double dot(const Point& a, const Point& b) { return a[0]*b[0]+a[1]*b[1]; }
inline double norm(const Point& p) { return std::hypot(p[0], p[1]); }
inline Point axis(double heading) { return {std::cos(radians(heading)), std::sin(radians(heading))}; }

inline int sample_int(const arena::Observation& obs, const char* id, int missing = 0) {
    const auto* row = obs.latest(id);
    return row && !row->values.empty() && obs.now_ms - row->at_ms <= 60 ? row->values[0] : missing;
}

struct Attitude {
    double roll, pitch, yaw, yaw_rate, pitch_rate, roll_rate;

    // SDK pitch is positive nose-down, the 2025 IMU used the opposite sign.
    bool level() const { return std::abs(pitch) < 12. && std::abs(roll) < 13.; }
    bool upright() const { return std::abs(roll) < 58. && std::abs(pitch) < 60.; }
};

inline std::optional<Attitude> attitude(const arena::Sample* row) {
    if (!row || row->values.size() != 6) return std::nullopt;
    return Attitude{.01*row->values[0], .01*row->values[1], .01*row->values[2],
                    .01*row->values[5], .01*row->values[4], .01*row->values[3]};
}

struct EdgeInputs {
    int front_left, front_right, rear_left, rear_right;

    bool front_lost() const { return front_left == 0 || front_right == 0; }
    bool rear_lost() const { return rear_left == 0 || rear_right == 0; }
    bool both_front_lost() const { return front_left == 0 && front_right == 0; }
    bool both_rear_lost() const { return rear_left == 0 && rear_right == 0; }
    bool both_front_offline() const { return front_left < 0 && front_right < 0; }
    bool rear_supported() const { return rear_left > 0 && rear_right > 0; }
    bool supported() const {
        const int present = (front_left > 0) + (front_right > 0) + (rear_left > 0) + (rear_right > 0);
        return present >= 3 && !front_lost() && !rear_lost();
    }
};

inline EdgeInputs read_edges(const arena::Observation& obs) {
    return {sample_int(obs, "edge/front_left", -1), sample_int(obs, "edge/front_right", -1),
            sample_int(obs, "edge/rear_left", -1), sample_int(obs, "edge/rear_right", -1)};
}
}
