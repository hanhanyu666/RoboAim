#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <vector>
#include "bot.hpp"

extern "C" {
#include "Task_Main.h"
}

// Competition controller for the reference car. It adjusts commands when
// onboard samples indicate a need to avoid a block, disengage, or return inward.
class ArenaDrive {
public:
    explicit ArenaDrive(bool yellow_edge_enabled) : yellow_edge_enabled_(yellow_edge_enabled) {}

    arena::Action step(const arena::Observation& observation, arena::Action requested,
                       CarState state) {
        mode_ = "native";
        const auto* imu = observation.latest("imu/body");
        if (!imu || imu->values.size() != 6 || observation.now_ms - imu->at_ms > 60) {
            edge_limit_since_ = -1;
            return requested;
        }
        const double yaw = imu->values[2] * radians / 100.;
        const double yaw_rate = imu->values[5] * radians / 100.;
        const auto* scan = observation.latest("lidar/body");
        update_position(scan, yaw, yaw_rate, imu->at_ms);
        update_laser_position(observation, *imu, yaw);

        if (state == STATE_INIT || state == STATE_OFF_STAGE_SEARCH || state == STATE_REENTER_STAGE) {
            clear_recovery();
            avoid_heading_.reset();
            disengage_since_ = -1;
            push_since_ = -1;
            return requested;
        }

        auto action = requested;

        const int age = observation.now_ms - position_ms_;
        const auto estimated = age <= 220 ? estimate_position(age) : std::nullopt;
        const double roll = imu->values[0] * radians / 100.;
        const double pitch = imu->values[1] * radians / 100.;
        const auto* range = observation.latest("laser/fore_aft");
        if (const auto maneuver = disengage(observation.now_ms, state, action, estimated,
                                            yaw, yaw_rate, roll, pitch, range)) {
            action = *maneuver;
        } else if (state == STATE_AVOID_FRIENDLY_BLOCK) {
            action = avoid_friendly_block(estimated, yaw, yaw_rate, requested.lift);
        } else {
            avoid_heading_.reset();
        }

        if (!estimated) {
            edge_limit_since_ = -1;
            if (recovering_ && disengage_since_ < 0) {
                mode_ = "edge-brake";
                return wheels(0., 0., requested.lift);
            }
            return action;
        }
        const Point xy = *estimated;
        const double radius = extent(xy);
        if (radius > 1.30) {
            clear_recovery();
            return requested;
        }

        const Point front{std::cos(yaw), std::sin(yaw)};
        const double forward = (action.left + action.right) / 2.;
        const double turn = (action.right - action.left) / 2.;
        const auto* body_edge = observation.latest("edge/body");
        const auto* shovel_edge = yellow_edge_enabled_ ? observation.latest("edge_yellow/shovel") : nullptr;
        const bool optical_edge = missing_deck(body_edge, observation.now_ms) ||
                                  missing_deck(shovel_edge, observation.now_ms);
        const auto* tag = observation.latest("tag/body");
        // Let a confirmed charge reach a fresh enemy or neutral tag. The
        // measured outward drift can still trigger recovery before contact.
        const auto target = arena::largest_april_tag(tag);
        const bool push_target = state == STATE_ATTACK && target && observation.now_ms - tag->at_ms <= 90 &&
                                 (target->id == 0 || target->id == enemy_tag_);
        double allowed = std::abs(forward);
        bool braking_distance_exhausted = false;
        for (int axis = 0; axis < 2; ++axis) {
            const double side = xy[axis] < 0. ? -1. : 1.;
            const double along = front[axis] * side * (forward < 0. ? -1. : 1.);
            const double reach = std::max(.110 * std::abs(front[axis]) + .146 * std::abs(front[1-axis]),
                                          .148 * std::abs(front[axis]) + .122 * std::abs(front[1-axis]));
            const double margin = deck_edge - std::abs(xy[axis]) - reach;
            const double outward_velocity = std::max(0., side * velocity_[axis]);
            if (std::abs(xy[axis]) > .86 && outward_velocity > .20 &&
                stopping_distance(outward_velocity) >= margin) {
                braking_distance_exhausted = true;
            }
            if (along > .12) {
                const double v_max = permitted_speed(std::max(0., margin - (push_target ? .010 : .045)));
                allowed = std::min(allowed, v_max / (2.75 * along));
            }
        }

        const bool speed_limited = allowed + .001 < std::abs(forward);
        const bool stopped_by_limit = !recovering_ && disengage_since_ < 0 && speed_limited &&
                                      std::abs(forward) >= .12 && allowed <= .05;
        if (!stopped_by_limit) {
            edge_limit_since_ = -1;
        } else if (edge_limit_since_ < 0) {
            edge_limit_since_ = observation.now_ms;
        }
        // The brakes can hold the car before an optical sensor reaches the edge.
        const bool edge_limit_stall = edge_limit_since_ >= 0 &&
                                      observation.now_ms - edge_limit_since_ >= 240;
        if (!recovering_ && (radius >= 1.045 || braking_distance_exhausted || edge_limit_stall ||
                             (radius >= .89 && (optical_edge || state == STATE_EDGE_ESCAPE)))) {
            recovering_ = true;
            if (radius > .90 && projected_extent(xy, yaw, -.28) < radius - .09) {
                retreat_heading_ = yaw;
            }
        }
        if (recovering_ && disengage_since_ < 0) {
            if (const auto maneuver = recover(xy, yaw, yaw_rate,
                                              !optical_edge && state != STATE_EDGE_ESCAPE,
                                              requested.lift)) {
                return *maneuver;
            }
        }
        if (speed_limited) {
            if (disengage_since_ < 0) mode_ = "edge-limit";
            return wheels(std::copysign(allowed, forward), turn, requested.lift);
        }
        return action;
    }

    const char* mode() const { return mode_; }
    void set_team(const std::string& team) { enemy_tag_ = team == "blue" ? 2 : 1; }
    static std::optional<std::array<double, 2>> locate_from_lidar(const std::vector<int>& scan, double yaw) {
        return wall_position(scan, yaw);
    }

private:
    using Point = std::array<double, 2>;
    static constexpr double radians = 3.14159265358979323846 / 180.;
    static constexpr double deck_edge = 1.188;
    static constexpr double recovery_clearance = .82;
    static constexpr double retreat_clearance = .90;
    static constexpr double reaction_time = .10;
    static constexpr double braking_deceleration = 6.;

    const bool yellow_edge_enabled_;
    int scan_ms_ = -1;
    int position_ms_ = -1000;
    int enemy_tag_ = -1;
    std::optional<Point> position_;
    Point velocity_{};
    bool recovering_ = false;
    int edge_limit_since_ = -1;
    std::optional<double> retreat_heading_;
    std::optional<double> recovery_heading_;
    std::optional<double> avoid_heading_;
    int laser_ms_ = -1;
    int push_since_ = -1;
    Point push_origin_{};
    int disengage_since_ = -1;
    int retry_after_ = 0;
    double disengage_yaw_ = 0.;
    double reverse_pwm_ = 0.;
    double yaw_direction_ = 1.;
    const char* mode_ = "native";

    static double angle(double heading) { return std::remainder(heading, 360. * radians); }

    static double steer(double error, double yaw_rate, double limit) {
        return std::clamp(1.15 * error - .12 * yaw_rate, -limit, limit);
    }

    static arena::Action wheels(double forward, double turn, double lift) {
        return {std::clamp(forward - turn, -1., 1.), std::clamp(forward + turn, -1., 1.), lift};
    }

    static double stopping_distance(double velocity) {
        return reaction_time * velocity + velocity * velocity / (2. * braking_deceleration);
    }

    static double permitted_speed(double distance) {
        const double reaction = braking_deceleration * reaction_time;
        return std::sqrt(reaction * reaction + 2. * braking_deceleration * distance) - reaction;
    }

    static bool missing_deck(const arena::Sample* sample, int now) {
        return sample && sample->values.size() == 2 && now - sample->at_ms <= 50 &&
               (sample->values[0] == 0 || sample->values[1] == 0);
    }

    static double extent(const Point& position) {
        return std::max(std::abs(position[0]), std::abs(position[1]));
    }

    std::optional<Point> estimate_position(int age) const {
        if (!position_) return std::nullopt;
        const double drift_time = std::min(age * .001, .075);
        Point xy = *position_;
        for (int axis = 0; axis < 2; ++axis) {
            xy[axis] += std::clamp(drift_time * velocity_[axis], -.12, .12);
        }
        return xy;
    }

    static double projected_extent(const Point& position, double yaw, double distance) {
        return extent({position[0] + std::cos(yaw) * distance,
                       position[1] + std::sin(yaw) * distance});
    }

    arena::Action avoid_friendly_block(const std::optional<Point>& position, double yaw,
                                      double yaw_rate, double lift) {
        if (!avoid_heading_) {
            const double left = angle(yaw + 100. * radians);
            const double right = angle(yaw - 100. * radians);
            avoid_heading_ = position && projected_extent(*position, right, .36) <
                                         projected_extent(*position, left, .36) ? right : left;
        }
        // A tag supplies an ID but no bearing or range. Pass it at a wide angle,
        // choosing the side that leaves more room on the stage.
        const double error = angle(*avoid_heading_ - yaw);
        const double speed = .34 * std::clamp((.57 - std::abs(error)) / .30, 0., 1.);
        mode_ = speed > .01 ? "own-block-bypass" : "own-block-turn";
        return wheels(speed, steer(error, yaw_rate, .51), lift);
    }

    std::optional<arena::Action> disengage(int now, CarState state, const arena::Action& requested,
                                           const std::optional<Point>& position, double yaw,
                                           double yaw_rate, double roll, double pitch,
                                           const arena::Sample* range) {
        const double tilt = std::max(std::abs(roll), std::abs(pitch));
        const bool valid_range = range && range->values.size() == 2 && now - range->at_ms <= 65;
        const bool close_front = valid_range && range->values[0] >= 0 && range->values[0] < 185;
        const bool loaded = state == STATE_ATTACK && close_front && position &&
                            (requested.left + requested.right) / 2. > .34;
        if (!loaded) push_since_ = -1;
        if (loaded && (push_since_ < 0 || std::hypot((*position)[0] - push_origin_[0],
                                                   (*position)[1] - push_origin_[1]) >= .075)) {
            push_since_ = now;
            push_origin_ = *position;
        }
        const bool stalled_push = push_since_ >= 0 && now - push_since_ >= 850;
        const bool front_wedged = recovering_ && pitch < -12. * radians && close_front;
        const bool wedged = recovering_ && tilt > 19. * radians;
        const bool lost_at_edge = recovering_ && now - position_ms_ > 410;
        const auto& last = position ? position : position_;
        if (disengage_since_ < 0 && now >= retry_after_ && (stalled_push || front_wedged || wedged || lost_at_edge)) {
            disengage_since_ = now;
            push_since_ = -1;
            retreat_heading_.reset();
            recovery_heading_.reset();
            const double turn = 65. * radians;
            if (std::abs(roll) > 15. * radians) {
                yaw_direction_ = roll > 0. ? -1. : 1.;
            } else {
                yaw_direction_ = last && projected_extent(*last, yaw - turn, .30) <
                                         projected_extent(*last, yaw + turn, .30) ? -1. : 1.;
            }
            disengage_yaw_ = angle(yaw + turn * yaw_direction_);
            // If pose is stale, a short reverse pulse needs a current clear rear
            // range and a recent fix well away from the edge.
            const bool rear_clear = valid_range && range->values[1] >= 250;
            const bool room = position ? (!valid_range || range->values[1] < 0 || rear_clear) &&
                                         projected_extent(*position, yaw, -.16) < 1.04
                : rear_clear && position_ && now - position_ms_ <= 900 && extent(*position_) < .88;
            reverse_pwm_ = room ? -.32 : 0.;
        }
        if (disengage_since_ < 0) return std::nullopt;

        const int elapsed = now - disengage_since_;
        const double error = angle(disengage_yaw_ - yaw);
        if (elapsed >= 780 || (elapsed >= 300 && std::abs(error) < .18 && tilt < 12. * radians)) {
            disengage_since_ = -1;
            retry_after_ = now + 260;
            return std::nullopt;
        }
        mode_ = "contact-release";
        const double speed = elapsed < 200 ? reverse_pwm_ : 0.;
        const double turn = elapsed < 200 && speed < 0. ? .20 * yaw_direction_
                                                       : steer(error, yaw_rate, .60);
        return wheels(speed, turn, requested.lift);
    }

    void clear_recovery() {
        recovering_ = false;
        edge_limit_since_ = -1;
        retreat_heading_.reset();
        recovery_heading_.reset();
    }

    static std::optional<double> return_heading(const Point& xy, double yaw) {
        constexpr double turn = 110. * radians;
        constexpr double look_ahead = .60;
        const double inward = std::atan2(-xy[1], -xy[0]);
        if (projected_extent(xy, yaw, look_ahead) < recovery_clearance) return yaw;
        if (std::abs(angle(inward - yaw)) <= turn) return inward;

        // Either diagonal is viable if the robot can reach the safe band along it.
        const double left = angle(yaw + turn);
        const double right = angle(yaw - turn);
        const double left_extent = return_extent(xy, left);
        const double right_extent = return_extent(xy, right);
        // Both capped turns can point toward another edge at a corner.
        if (std::min(left_extent, right_extent) > recovery_clearance) return std::nullopt;
        return left_extent <= right_extent ? left : right;
    }

    static double return_extent(const Point& xy, double yaw) {
        double best = projected_extent(xy, yaw, .25);
        for (double distance : {.50, .75, 1.0}) {
            best = std::min(best, projected_extent(xy, yaw, distance));
        }
        return best;
    }

    std::optional<arena::Action> recover(const Point& xy, double yaw, double yaw_rate,
                                          bool can_resume, double lift) {
        const double radius = extent(xy);
        if (retreat_heading_) {
            const bool needs_room = radius > retreat_clearance ||
                                    (radius > recovery_clearance - .04 && !return_heading(xy, yaw));
            if (needs_room && projected_extent(xy, yaw, -.15) < radius) {
                mode_ = "edge-return";
                return wheels(-.45, steer(angle(*retreat_heading_ - yaw), yaw_rate, .21), lift);
            }
        }
        retreat_heading_.reset();
        if (!recovery_heading_ ||
            projected_extent(xy, *recovery_heading_, .32) > std::max(.93, radius + .025)) {
            recovery_heading_ = return_heading(xy, yaw).value_or(std::atan2(-xy[1], -xy[0]));
        }
        const double error = angle(*recovery_heading_ - yaw);
        if (can_resume && radius < recovery_clearance &&
            std::abs(error) < .20 && std::abs(yaw_rate) < 1.10) {
            clear_recovery();
            return std::nullopt;
        }
        const double drive = radius < recovery_clearance ? 0. :
                             .45 * std::clamp((.70 - std::abs(error)) / .48, 0., 1.);
        mode_ = drive > .01 ? "edge-return" : "edge-turn";
        return wheels(drive, steer(error, yaw_rate, .52), lift);
    }

    void update_position(const arena::Sample* scan, double yaw, double yaw_rate, int yaw_ms) {
        if (!scan || scan->values.size() != 500 || scan->at_ms == scan_ms_) return;
        scan_ms_ = scan->at_ms;
        const double dt = std::clamp((yaw_ms - scan_ms_) * .001, -.03, .03);
        const double scan_yaw = angle(yaw - dt * yaw_rate);
        if (const auto fix = wall_position(scan->values, scan_yaw)) accept_position(*fix, scan_ms_);
    }

    void accept_position(const Point& fix, int stamp) {
        const double elapsed = (stamp - position_ms_) * .001;
        for (int axis = 0; axis < 2; ++axis) {
            velocity_[axis] = position_ && elapsed > 0. && elapsed <= .3
                ? .78 * (fix[axis] - (*position_)[axis]) / elapsed + .22 * velocity_[axis] : 0.;
        }
        position_ = fix;
        position_ms_ = stamp;
    }

    void update_laser_position(const arena::Observation& observation, const arena::Sample& imu, double yaw) {
        if (observation.now_ms - position_ms_ <= 100) return;
        const auto* front_back = observation.latest("laser/fore_aft");
        const auto* sides = observation.latest("laser/sides");
        if (!front_back || !sides || front_back->values.size() != 2 || sides->values.size() != 2 ||
            front_back->at_ms != sides->at_ms || front_back->at_ms == laser_ms_ ||
            observation.now_ms - front_back->at_ms > 40 || std::abs(front_back->at_ms - imu.at_ms) > 25) return;
        laser_ms_ = front_back->at_ms;

        // The raised lidar can lose all walls while the chassis is tilted. The
        // four lower beams still measure them when the mount remains unobstructed.
        constexpr std::array<std::array<double, 3>, 4> mounts{{
            {.10072, 0., 0.}, {-.07870, 0., 180.}, {.00372, .10955, 90.}, {.00372, -.10955, -90.}}};
        constexpr double mount_z = -.0235;
        const double roll = imu.values[0] * radians / 100.;
        const double pitch = imu.values[1] * radians / 100.;
        const std::array<int, 4> range{front_back->values[0], front_back->values[1],
                                       sides->values[0], sides->values[1]};
        struct Beam { Point origin, direction; double range; };
        std::vector<Beam> beams;
        for (int i = 0; i < 4; ++i) {
            if (range[i] < 200 || range[i] > 4500) continue;
            const auto [x, y, bearing] = mounts[i];
            const double ry = std::cos(roll) * y - std::sin(roll) * mount_z;
            const double rz = std::sin(roll) * y + std::cos(roll) * mount_z;
            const double px = std::cos(pitch) * x + std::sin(pitch) * rz;
            const Point origin{px * std::cos(yaw) - ry * std::sin(yaw),
                               px * std::sin(yaw) + ry * std::cos(yaw)};
            const double heading = yaw + bearing * radians;
            beams.push_back({origin, {std::cos(heading), std::sin(heading)}, range[i] * .001});
        }
        if (beams.size() < 3) return;

        std::optional<Point> best;
        double residual = .065;
        for (const auto& x : beams) {
            if (std::abs(x.direction[0]) < .25) continue;
            for (const auto& y : beams) {
                if (&x == &y || std::abs(y.direction[1]) < .25) continue;
                const Point xy{std::copysign(1.9, x.direction[0]) - x.origin[0] - x.range * x.direction[0],
                               std::copysign(1.9, y.direction[1]) - y.origin[1] - y.range * y.direction[1]};
                if (extent(xy) > 1.40) continue;
                int inliers = 0;
                double error = 0.;
                for (const auto& beam : beams) {
                    double wall_distance = 10.;
                    for (int axis = 0; axis < 2; ++axis) {
                        const double dir = beam.direction[axis];
                        if (std::abs(dir) > .05) {
                            wall_distance = std::min(wall_distance,
                                (std::copysign(1.9, dir) - xy[axis] - beam.origin[axis]) / dir);
                        }
                    }
                    const double difference = std::abs(wall_distance - beam.range);
                    if (difference <= .06) {
                        ++inliers;
                        error += difference;
                    }
                }
                if (inliers >= 3 && error < residual) {
                    best = xy;
                    residual = error;
                }
            }
        }
        if (best) accept_position(*best, laser_ms_);
    }

    static std::optional<Point> wall_position(const std::vector<int>& scan, double yaw) {
        std::array<std::vector<double>, 4> returns;
        for (int i = 0; i < int(scan.size()); ++i) {
            if (scan[i] < 25 || scan[i] > 5500) continue;
            const double bearing = yaw + i * .72 * radians;
            const int wall = int(std::round(bearing / (90. * radians)));
            const double difference = bearing - wall * 90. * radians;
            if (std::abs(difference) < .20) {
                returns[(wall + 4) % 4].push_back(.001 * scan[i] * std::cos(difference));
            }
        }
        std::array<double, 4> walls{};
        for (int i = 0; i < 4; ++i) {
            auto& distances = returns[i];
            if (distances.size() < 7) return wall_position_wide(scan, yaw);
            // A robot or block can shorten a beam. Use a high percentile and
            // require both opposite wall pairs to match the known arena width.
            const auto upper = distances.end() - 4;
            std::nth_element(distances.begin(), upper, distances.end());
            walls[i] = *upper;
        }
        if (std::abs(walls[0] + walls[2] - 3.8) > .065 ||
            std::abs(walls[1] + walls[3] - 3.8) > .065) return wall_position_wide(scan, yaw);
        return Point{(walls[2] - walls[0]) / 2., (walls[3] - walls[1]) / 2.};
    }

    static std::optional<Point> wall_position_wide(const std::vector<int>& scan, double yaw) {
        std::array<std::vector<double>, 4> projected;
        for (int i = 0; i < int(scan.size()); ++i) {
            if (scan[i] < 25 || scan[i] > 5500) continue;
            const double bearing = yaw + i * .72 * radians;
            const Point ray{std::cos(bearing), std::sin(bearing)};
            for (int axis = 0; axis < 2; ++axis) {
                if (std::abs(ray[axis]) >= .15) {
                    projected[2 * axis + (ray[axis] < 0)].push_back(.001 * scan[i] * std::abs(ray[axis]));
                }
            }
        }
        // Beams from a wall agree after projection, even when its straight-ahead
        // sector is occluded by another car. Require both wall pairs to span 3.8 m.
        struct Cluster { double distance; int count; };
        std::array<std::vector<Cluster>, 4> clusters;
        for (int wall = 0; wall < 4; ++wall) {
            auto& distances = projected[wall];
            std::sort(distances.begin(), distances.end());
            std::size_t end = 0;
            for (std::size_t start = 0; start < distances.size(); ++start) {
                while (end < distances.size() && distances[end] - distances[start] <= .017) ++end;
                const int count = static_cast<int>(end - start);
                if (count >= 8) clusters[wall].push_back({distances[(start + end - 1) / 2], count});
            }
        }
        Point position{};
        for (int axis = 0; axis < 2; ++axis) {
            int support = 0;
            for (const auto& a : clusters[2 * axis]) {
                for (const auto& b : clusters[2 * axis + 1]) {
                    const int count = std::min(a.count, b.count);
                    if (count > support && std::abs(a.distance + b.distance - 3.8) < .04) {
                        position[axis] = (b.distance - a.distance) / 2.;
                        support = count;
                    }
                }
            }
            if (!support) return std::nullopt;
        }
        return position;
    }
};
