#include "bot.hpp"
#include "../../../firmware/legacy/close_tracking.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr double pi = 3.141592653589793;
constexpr double radians(double degrees) { return degrees * pi / 180.; }

struct Probe {
    const char* channel;
    double bearing;
};

enum Channel : std::size_t {
    front, front_left, front_right, outer_left, outer_right,
    rear_diagonal_left, rear_diagonal_right, side_left, side_right, rear
};

constexpr std::array<Probe, 10> adc{{
    {"adc/front", 0.},
    {"adc/front_left", 37.}, {"adc/front_right", -37.},
    {"adc/outer_left", 74.}, {"adc/outer_right", -74.},
    {"adc/rear_diagonal_left", 137.}, {"adc/rear_diagonal_right", -137.},
    {"adc/side_left", 90.}, {"adc/side_right", -90.}, {"adc/rear", 180.}
}};
constexpr std::array<const char*, 4> edge{{
    "edge/front_left", "edge/front_right", "edge/rear_left", "edge/rear_right"
}};

arena::Action drive(double speed, double turn = 0.) {
    return {std::clamp(speed - turn, -.82, .82), std::clamp(speed + turn, -.82, .82), 0.};
}

int value(const arena::Observation& obs, const char* name) {
    const auto* s = obs.latest(name);
    return s && !s->values.empty() ? s->values.front() : 0;
}

double error_to(double target, double yaw) {
    return std::remainder(target - yaw, 360.);
}

class Bot {
    enum class Mode { climb, align, patrol, recover };
    Mode mode = Mode::climb;
    int since = 0, off_since = 0, visible_at = -1000, tipped_at = -1000;
    int slope_since = -1, slide_until = 0, ledge_since = -1;
    int launch_gray = 0, camp = 0;
    int retreat_until = 0, dodge_until = 0, dodge_direction = 1;
    int edge_until = 0, edge_brake_until = 0, patrol_direction = 1, last_reflectance = -1;
    int corner_redirect_after = 0;
    double arena_heading = 0., entry_heading = 0., destination = 0., target = 0., recovery_strength = 0.;
    double wall_strength = 0., wall_heading = 0., slide_speed = 0.;
    double edge_heading = 0.;
    double reflectance_trend = 0.;
    double target_advance = 0., target_turn = 0.;
    bool initialized = false, pitched = false, retrying = false, recovery_heading_found = false;
    std::array<double, adc.size()> filtered{};

    void change(Mode next, int now) {
        mode = next;
        since = now;
        off_since = 0;
        tipped_at = -1000;
        ledge_since = -1;
        last_reflectance = -1;
        reflectance_trend = 0.;
        if (next == Mode::climb) pitched = false;
        if (next == Mode::recover) {
            retrying = true;
            recovery_strength = wall_strength = 0.;
            recovery_heading_found = false;
            slope_since = -1;
            slide_until = 0;
            dodge_until = 0;
            edge_until = edge_brake_until = 0;
            visible_at = -1000;
        }
    }

    void read_adc(const arena::Observation& obs) {
        for (std::size_t i = 0; i < adc.size(); ++i)
            filtered[i] = .52 * filtered[i] + .48 * value(obs, adc[i].channel);
    }

    std::optional<double> own_block_ahead(const arena::Observation& obs) const {
        const auto* frame = obs.latest("tag/body");
        if (!frame || obs.now_ms - frame->at_ms > 70) return std::nullopt;
        const auto tag = arena::largest_april_tag(frame, camp);
        if (!tag) return std::nullopt;
        // Focus on the lane in front of the shovel. A visible side block need
        // not interrupt a frontal engagement with another car.
        int near_x = 320, far_x = 0, near_y = 240, far_y = 0, sum = 0;
        for (const auto& p : tag->corners) {
            near_x = std::min(near_x, p[0]);
            far_x = std::max(far_x, p[0]);
            near_y = std::min(near_y, p[1]);
            far_y = std::max(far_y, p[1]);
            sum += p[0];
        }
        const double offset = sum * .25 - 159.5;
        const bool close = far_y - near_y >= 28;
        const double lane = std::max(close ? 45. : 28., (far_x - near_x) * (close ? 1.10 : .75));
        if (std::abs(offset) > lane || (!close && filtered[front] < 21000.)) return std::nullopt;
        return offset;
    }

    void track(int now, double yaw, bool dark_floor) {
        const auto strongest = [this](std::array<Channel, 3> channels) {
            return *std::max_element(channels.begin(), channels.end(),
                                     [this](Channel a, Channel b) { return filtered[a] < filtered[b]; });
        };
        const Channel left = strongest({outer_left, side_left, rear_diagonal_left});
        const Channel right = strongest({outer_right, side_right, rear_diagonal_right});
        auto command = Legacy_TrackingCommand(
            int(filtered[front]), int(filtered[front_left]), int(filtered[front_right]),
            int(filtered[left]), int(filtered[right]), int(filtered[rear]), false, dark_floor, false);
        // A wide object seen by both diagonals straddles the nose.
        const double imbalance = filtered[front_left] - filtered[front_right];
        if (command.target != LEGACY_FRONT &&
            std::min(filtered[front_left], filtered[front_right]) > 23000. && std::abs(imbalance) < 6500.)
            command = {LEGACY_FRONT, 56, int(imbalance / 550.)};
        if (command.target == LEGACY_FRONT) {
            target = yaw + 1.6 * command.turn;
            target_advance = command.speed * .01;
            target_turn = .25;
        } else if (command.target == LEGACY_DIAGONAL || command.target == LEGACY_SIDE) {
            const Channel channel = command.target == LEGACY_DIAGONAL
                ? (command.turn > 0 ? front_left : front_right)
                : (command.turn > 0 ? left : right);
            target = yaw + adc[channel].bearing;
            target_advance = command.target == LEGACY_DIAGONAL ? .48 : .39;
            target_turn = command.target == LEGACY_DIAGONAL ? .40 : .44;
        } else if (command.target == LEGACY_REAR) {
            target = yaw + (filtered[rear_diagonal_left] >= filtered[rear_diagonal_right] ? 166. : -166.);
            target_advance = .34;
            target_turn = .41;
        } else {
            return;
        }
        visible_at = now;
    }

    std::optional<arena::Action> handle_edge(int now, double yaw, double yaw_rate,
                                            bool fl, bool fr, bool rl, bool rr, int gray_left, int gray_right) {
        if (!fl || !fr) {
            const int previous_direction = patrol_direction;
            if (fl != fr) patrol_direction = fl ? 1 : -1;
            else if (std::abs(gray_left - gray_right) > 400)
                patrol_direction = gray_left > gray_right ? 1 : -1;
            if (now >= edge_until || previous_direction != patrol_direction) edge_heading = yaw + patrol_direction * 72.;
            edge_until = now + 340;
            visible_at = -1000;
            const bool over_one_side = fl != fr && ((!fl && !rl) || (!fr && !rr));
            if ((!rl && !rr) || over_one_side) return drive(0., patrol_direction * .33);
            return drive(-.40, patrol_direction * .15);
        }
        if (!rl || !rr) {
            edge_until = edge_brake_until = 0;
            return drive(.31, std::clamp((gray_left - gray_right) / 12500., -.13, .13));
        }
        if (now < edge_brake_until) return drive(-.26, patrol_direction * .20);
        const double heading = error_to(edge_heading, yaw);
        if (now < edge_until && std::abs(heading) > 13.) {
            return drive(.09, std::clamp(.012 * heading - .00065 * yaw_rate, -.37, .37));
        }
        edge_until = 0;
        return std::nullopt;
    }

    arena::Action turn_away_early(int now, double yaw, int gray_left, int gray_right) {
        if (std::abs(gray_left - gray_right) > 280) patrol_direction = gray_left > gray_right ? 1 : -1;
        edge_heading = yaw + patrol_direction * 90.;
        edge_brake_until = now + 120;
        edge_until = now + 510;
        visible_at = -1000;
        return drive(-.26, patrol_direction * .20);
    }

    arena::Action patrol(int gray_left, int gray_right, double rim) {
        const int difference = gray_left - gray_right;
        if (rim > .35 && std::abs(difference) > 420) patrol_direction = difference > 0 ? 1 : -1;
        const double inward = std::clamp(difference / 12500., -.17, .17) * rim;
        return drive(.43 - .16 * rim, inward + patrol_direction * (.035 + .15 * rim));
    }

    double parallel_heading(double yaw) const {
        return arena_heading + 90. * std::round((yaw - arena_heading) / 90.);
    }

    bool floor_sample(int value, int tolerance) const {
        // At level ride height the three floor finishes give flat, repeatable readings.
        return std::abs(value - 2621) <= tolerance || std::abs(value - 6554) <= tolerance ||
               std::abs(value - 44564) <= tolerance || (launch_gray && std::abs(value - launch_gray) <= tolerance);
    }

    double inward_heading(int gray_left, int gray_right) const {
        const double bias = std::clamp((gray_left - gray_right) / 43., -43., 43.);
        return entry_heading + 180. - bias;
    }

    arena::Action turn_after_climb(double yaw, double yaw_rate) const {
        const double heading = error_to(destination, yaw);
        return drive(0., std::clamp(.011 * heading - .0008 * yaw_rate, -.42, .42));
    }

    arena::Action chase(int now, double yaw, double yaw_rate, double rim, int gray_left, int gray_right) const {
        const double bearing = error_to(target, yaw);
        const int light_difference = gray_left - gray_right;
        if (rim > .48 && std::abs(light_difference) > 650 && std::abs(bearing) > 30. && bearing * light_difference < 0.)
            return drive(.24, light_difference > 0 ? .27 : -.27);
        const double inward = rim * std::clamp(light_difference / 14000., -.14, .14);
        const double steer = std::clamp(.012 * bearing - .00055 * yaw_rate + inward, -target_turn, target_turn);
        const double aligned = std::clamp((66. - std::abs(bearing)) / 44., 0., 1.);
        const double speed_limit = now - visible_at > 75 ? .34 : .74 - .36 * rim;
        return drive(std::min(target_advance * aligned, speed_limit), steer);
    }

    std::array<double, 2> side_lip() const {
        return {filtered[side_left] - std::max(filtered[outer_left], filtered[rear_diagonal_left]),
                filtered[side_right] - std::max(filtered[outer_right], filtered[rear_diagonal_right])};
    }

    void look_for_deck(double yaw) {
        const double axis = parallel_heading(yaw);
        if (std::abs(error_to(axis, yaw)) >= 13.) return;
        // Judge the two low ADCs while they are normal to the stage edges.
        const auto [left, right] = side_lip();
        const double strength = std::max(left, right);
        const double low_reading = filtered[left > right ? side_left : side_right];
        if (strength > recovery_strength) {
            recovery_strength = strength;
            destination = axis + (left > right ? -90. : 90.);
        }
        if (strength > 16000. && low_reading > 30000.) {
            destination = axis + (left > right ? -90. : 90.);
            recovery_heading_found = true;
        }
        const double clear_back = filtered[front] - filtered[rear];
        if (filtered[front] > LEGACY_CLOSE_ADC && filtered[rear] < LEGACY_SIDE_ADC && clear_back > wall_strength) {
            wall_strength = clear_back;
            wall_heading = axis;
        }
    }

    arena::Action recover(int now, double yaw, double yaw_rate, double pitch, double roll) {
        const int elapsed = now - since;
        if (elapsed < 120) return {};
        if (std::abs(roll) > 65. || std::abs(pitch) > 50.) return {};
        if (now < slide_until && std::abs(pitch) >= 5.) return drive(slide_speed);
        const bool on_slope = std::abs(pitch) >= 7. && std::abs(pitch) <= 38. &&
                              std::abs(roll) < 22. && std::abs(yaw_rate) < 24.;
        if (!on_slope) slope_since = -1;
        else if (slope_since < 0) slope_since = now;
        else if (now - slope_since >= 240) {
            slide_speed = pitch > 0. ? .38 : -.38;
            slide_until = now + 320;
            slope_since = -1;
            return drive(slide_speed);
        }
        if (elapsed < 1340 && !recovery_heading_found) {
            if (std::abs(pitch) < 10. && std::abs(roll) < 13.) look_for_deck(yaw);
            if (!recovery_heading_found) return drive(0., .36);
        }
        const double climb_heading = recovery_strength > 10000.
            ? destination : wall_strength > 9000. ? wall_heading : parallel_heading(entry_heading);
        const double heading = error_to(climb_heading, yaw);
        if (std::abs(heading) < 12. || elapsed > 2600) {
            entry_heading = climb_heading;
            change(Mode::climb, now);
            return drive(-.24);
        }
        return drive(0., std::clamp(.0085 * heading - .0011 * yaw_rate, -.38, .38));
    }

public:
    void init(const arena::Config& config) {
        since = config.started_ms;
        camp = config.team == "blue" ? 1 : 2;
    }

    arena::Action step(const arena::Observation& obs) {
        const auto* imu = obs.latest("imu/body");
        if (!imu || imu->values.size() < 6) return {};
        const int now = obs.now_ms;
        const double roll = imu->values[0] * .01;
        const double pitch = imu->values[1] * .01;
        const double yaw = imu->values[2] * .01;
        const double yaw_rate = imu->values[5] * .01;
        const bool fl = value(obs, edge[0]) != 0;
        const bool fr = value(obs, edge[1]) != 0;
        const bool rl = value(obs, edge[2]) != 0;
        const bool rr = value(obs, edge[3]) != 0;
        const int gray = value(obs, "gray/deck");
        const int gray_left = value(obs, "gray/edge_left");
        const int gray_right = value(obs, "gray/edge_right");
        if (!initialized) {
            arena_heading = entry_heading = yaw;
            launch_gray = gray;
            initialized = true;
        }
        read_adc(obs);

        if (mode == Mode::climb) {
            const int elapsed = now - since;
            pitched = pitched || std::abs(pitch) > 11.;
            const bool level = std::abs(pitch) < 9. && std::abs(roll) < 10.;
            const bool flat_floor = floor_sample(gray, 100) && floor_sample(gray_left, 100) && floor_sample(gray_right, 100);
            const bool deck_surface = std::max({gray, gray_left, gray_right}) >= 3300 &&
                                      std::abs(gray - launch_gray) > 400 && !flat_floor;
            if (elapsed >= (retrying ? 380 : 1100) && level && fl && fr && rl && rr && pitched && deck_surface) {
                destination = inward_heading(gray_left, gray_right);
                change(Mode::align, now);
                return turn_after_climb(yaw, yaw_rate);
            }
            if (retrying && !pitched && level && flat_floor && elapsed >= 200 && now >= corner_redirect_after) {
                const double axis = parallel_heading(yaw);
                const auto [left, right] = side_lip();
                const double strength = std::max(left, right);
                if (std::abs(error_to(axis, yaw)) < 12. && strength > 15500. &&
                    filtered[left > right ? side_left : side_right] > 30000.) {
                    // Back along the outside lane until a square-on reentry is available.
                    change(Mode::recover, now);
                    destination = axis + (left > right ? -90. : 90.);
                    recovery_strength = strength;
                    recovery_heading_found = true;
                    corner_redirect_after = now + 1000;
                    since = now - 120;
                    return recover(now, yaw, yaw_rate, pitch, roll);
                }
            }
            if (retrying && level && !pitched && elapsed >= 160 && filtered[rear] > 30000.) {
                change(Mode::recover, now);
                return drive(.28);
            }
            if (elapsed >= (retrying && !pitched ? 1300 : 2220)) {
                change(Mode::recover, now);
                return drive(.20);
            }
            const double speed = -std::min(.74, .18 + .00120 * elapsed);
            const double steer = std::clamp(.7 * radians(error_to(entry_heading, yaw)), -.14, .14);
            return {speed - steer, speed + steer, 0.};
        }

        if (mode == Mode::recover) return recover(now, yaw, yaw_rate, pitch, roll);

        const int darkest = std::min({gray, gray_left, gray_right});
        const int brightest = std::max({gray, gray_left, gray_right});
        const int reflectance = gray + gray_left + gray_right - darkest - brightest;
        const int support = int(fl) + int(fr) + int(rl) + int(rr);
        if (support <= 2 && reflectance < 4100) tipped_at = now;
        const bool level = std::abs(pitch) < 9. && std::abs(roll) < 10.;
        if (level && support == 4 && last_reflectance >= 0)
            reflectance_trend = .68 * reflectance_trend + .32 * std::clamp(reflectance - last_reflectance, -900, 900);
        else reflectance_trend = 0.;
        last_reflectance = level && support == 4 ? reflectance : -1;
        const bool floor_color = floor_sample(gray, 180) && floor_sample(gray_left, 180) && floor_sample(gray_right, 180);
        // A slow slide off the side need not interrupt all four downward beams.
        const bool flat_floor = support == 4 && std::abs(pitch) < 3. && std::abs(roll) < 3. && floor_color;
        const bool falling = (support == 0 && reflectance < 4100) ||
                             flat_floor || (now - tipped_at < 850 && floor_color && level && support >= 3);
        if (!falling) off_since = 0;
        else if (!off_since) off_since = now;
        else if (now - off_since >= 90) {
            change(Mode::recover, now);
            return {};
        }

        const bool on_ledge = std::abs(roll) >= 14. && std::abs(pitch) < 12. &&
                              reflectance < 1450 && brightest - darkest > 1400;
        if (!on_ledge) ledge_since = -1;
        else if (ledge_since < 0) ledge_since = now;
        else if (now - ledge_since >= 220) {
            const double downhill = gray_left > gray_right ? -.16 : .16;
            return drive(.30, downhill);
        }

        if (const auto action = handle_edge(now, yaw, yaw_rate, fl, fr, rl, rr, gray_left, gray_right))
            return *action;
        if (now < dodge_until) {
            if (now < retreat_until && rl && rr) return drive(-LEGACY_RETREAT_PWM * .01);
            if (now < retreat_until) {
                retreat_until = now;
                dodge_until = now + LEGACY_PIVOT_MS;
            }
            const double turn = reflectance < 6900 ? .22 : LEGACY_PIVOT_PWM * .01;
            return drive(0., dodge_direction * turn);
        }
        if (mode == Mode::align) {
            const double heading = error_to(destination, yaw);
            if (std::abs(heading) < 15. || now - since > 880) change(Mode::patrol, now);
            else return turn_after_climb(yaw, yaw_rate);
        }

        // Brake while the switches still see the deck if the light is steadily falling.
        if ((reflectance < 9300 && reflectance_trend < -180.) ||
            (reflectance < 5100 && reflectance_trend < -65.))
            return turn_away_early(now, yaw, gray_left, gray_right);
        const double before_edge = reflectance + std::clamp(5. * reflectance_trend, -1750., 0.);
        const double rim = std::clamp((9800. - before_edge) / 6500., 0., 1.);
        if (const auto own = own_block_ahead(obs)) {
            retreat_until = now + Legacy_RetreatDuration(int(filtered[front]));
            dodge_until = retreat_until + LEGACY_PIVOT_MS;
            if (rim > .45 && std::abs(gray_left - gray_right) > 650)
                dodge_direction = gray_left > gray_right ? 1 : -1;
            else
                dodge_direction = *own < 0. ? -1 : 1;
            visible_at = -1000;
            return drive(-LEGACY_RETREAT_PWM * .01);
        }
        track(now, yaw, rim > .6);
        if (now - visible_at < 140) return chase(now, yaw, yaw_rate, rim, gray_left, gray_right);
        return patrol(gray_left, gray_right, rim);
    }
};
}

int main() {
    Bot bot;
    return arena::run(bot);
}
