#pragma once
#include "crew.hpp"
#include <cmath>
#include <deque>
#include <iterator>

namespace arena {
class CrewPoseHistory {
    struct Sample {
        int ms;
        double x, y, yaw;
    };

    std::deque<Sample> samples;

    static bool moved(const Sample& from, const Sample& to) {
        const double dx = to.x - from.x;
        const double dy = to.y - from.y;
        return dx * dx + dy * dy >= .03 * .03 ||
               std::abs(std::remainder(to.yaw - from.yaw, 360.)) >= 10.;
    }

public:
    bool stationary(const CrewObservation& observation) {
        if (!observation.own_position || !observation.own_attitude) {
            samples.clear();
            return false;
        }
        const auto& position = *observation.own_position;
        const Sample current{observation.now_ms, position.x_m, position.y_m, observation.own_attitude->yaw_deg};
        samples.push_back(current);
        const int cutoff = current.ms - 500;
        while (samples.size() > 1 && samples[1].ms <= cutoff) samples.pop_front();
        auto first = samples.front();
        if (first.ms > cutoff) return false;
        if (first.ms < cutoff) {
            const auto& next = samples[1];
            const double fraction = double(cutoff - first.ms) / (next.ms - first.ms);
            first.x += (next.x - first.x) * fraction;
            first.y += (next.y - first.y) * fraction;
            first.yaw += std::remainder(next.yaw - first.yaw, 360.) * fraction;
        }
        if (moved(first, current)) return false;
        for (auto sample = std::next(samples.begin()); sample != samples.end(); ++sample) {
            if (moved(*sample, current)) return false;
        }
        return true;
    }
};
}
