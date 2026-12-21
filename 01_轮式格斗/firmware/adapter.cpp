#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include "bot.hpp"

#ifndef ARENA_DANGER_MODEL
#define ARENA_DANGER_MODEL 1
#endif
#ifndef ARENA_TUNED_DRIVE
#define ARENA_TUNED_DRIVE 0
#endif
#ifndef ARENA_YELLOW_EDGE
#define ARENA_YELLOW_EDGE 1
#endif
#ifndef ARENA_GYRO_TRACK_PWM
#define ARENA_GYRO_TRACK_PWM 0
#endif
#ifndef ARENA_HALFTIME_GUARD
#define ARENA_HALFTIME_GUARD 0
#endif
#ifndef ARENA_WHEEL_PWM_LIMIT
#define ARENA_WHEEL_PWM_LIMIT 800
#endif

extern "C" {
#include "Task_Main.h"
#include "Task_Danger.h"
#include "Task_Stage.h"
#include "Track_Enemy.h"
#include "starship_tracking.h"
#include "StageModel.h"
#include "DangerModel.h"
#include "JY901S.h"
#include "LiDAR.h"
#include "LaserRange.h"
#include "Vision.h"
#include "Motor.h"
#include "cmsis_os.h"
}

#if ARENA_TUNED_DRIVE || ARENA_GYRO_TRACK_PWM
#include "arena_drive.hpp"
#endif

namespace {
constexpr bool yellow_edge_enabled = ARENA_YELLOW_EDGE != 0;
constexpr double wheel_pwm_limit = ARENA_WHEEL_PWM_LIMIT;

struct Task {
    void (*run)(void*);
    void* fiber = nullptr;
    uint32_t due = 0;
};

std::array<Task, 3> tasks{{{Task_Danger_Run}, {Task_Stage_Run}, {Task_Main_Run}}};
Task* current_task = nullptr;
void* scheduler = nullptr;
arena::Observation input;
uint32_t now = 0;
int origin = 0;
int next_tick = 0;
bool blue = true;
bool lidar_ready = false;
bool trace_decisions = false;
int lidar_stamp = -1;
#if ARENA_GYRO_TRACK_PWM
constexpr int target_fresh_ms = 140;
constexpr int target_hold_ms = 340;
constexpr double legacy_pwm_scale = 800. / wheel_pwm_limit;
int target_lidar_stamp = -1;
uint16_t target_distance = 0;
std::optional<double> lidar_yaw;
std::optional<double> target_heading;
#endif
#if ARENA_TUNED_DRIVE
uint32_t avoid_tag_until = 0;
#endif
uint32_t stage_evaluations = 0, danger_evaluations = 0;
std::array<int, 4> pwm{};

const arena::Sample* sample(const char* id, size_t size) {
    const auto* result = input.latest(id);
    return result && result->values.size() == size ? result : nullptr;
}

int value(const char* id, size_t size, size_t index, int fallback = -1) {
    const auto* result = sample(id, size);
    return result ? result->values[index] : fallback;
}

bool fresh(const arena::Sample* s, uint32_t timeout) {
    if (!s) return false;
    const int age = int(now) + origin - s->at_ms;
    return age >= 0 && age <= int(timeout);
}

void join_probes(const char* grouped, const char* first, const char* second, int offline) {
    if (sample(grouped, 2)) return;
    const auto* a = sample(first, 1);
    const auto* b = sample(second, 1);
    if (!a && !b) return;
    const int stamp = a && b ? std::max(a->at_ms, b->at_ms) : (a ? a : b)->at_ms;
    input.sensors[grouped] = {{stamp, {a && a->at_ms == stamp ? a->values.front() : offline,
                                      b && b->at_ms == stamp ? b->values.front() : offline}}};
}

#if ARENA_GYRO_TRACK_PWM
int target_age() {
    return int(now) + origin - target_lidar_stamp;
}

std::optional<double> track_error() {
    const auto* imu = sample("imu/body", 6);
    if (!g_enemy_tracker.enemy_info.is_found || !target_heading ||
        target_age() > target_hold_ms || !fresh(imu, 60)) return std::nullopt;
    return std::remainder(*target_heading - imu->values[2] * .01, 360.);
}

struct FriendlyBlock {
    double x, y; // metres forward and left of the chassis centre
};

constexpr double radians_per_degree = 3.141592653589793 / 180.;
constexpr double reentry_deck_inset = 1.17;
constexpr uint32_t half_turn_ms = 360;

arena::Action fixed_half_turn(int direction, double lift) {
    const double turn = direction * 550. / wheel_pwm_limit;
    return {-turn, turn, lift};
}

std::optional<std::array<double, 2>> reentry_position() {
    const auto* scan = sample("lidar/body", 500);
    if (!fresh(scan, 120) || !lidar_yaw) return std::nullopt;

    static int scan_stamp = -1;
    static std::optional<std::array<double, 2>> position;
    if (scan->at_ms != scan_stamp) {
        scan_stamp = scan->at_ms;
        const double heading = *lidar_yaw * radians_per_degree;
        position = ArenaDrive::locate_from_lidar(scan->values, heading);
        if (position) {
            (*position)[0] -= .00575 * std::cos(heading);
            (*position)[1] -= .00575 * std::sin(heading);
        }
    }
    return position;
}

bool wheels_inside_deck(const std::array<double, 2>& position, double heading) {
    constexpr double half_wheelbase = .0635, half_track = .1083;
    const double c = std::abs(std::cos(heading)), s = std::abs(std::sin(heading));
    return std::abs(position[0]) + half_wheelbase * c + half_track * s < reentry_deck_inset &&
           std::abs(position[1]) + half_wheelbase * s + half_track * c < reentry_deck_inset;
}

class ReentryFinish {
public:
    void start() {
        phase_ = Phase::Reverse;
        phase_since_ = now;
    }

    void start_opening_turn() {
        const auto* imu = sample("imu/body", 6);
        if (!fresh(imu, 60)) return;
        opening_position_ = reentry_position();
        opening_position_at_ = now;
        const double yaw = imu->values[2] * .01;
        opening_heading_ = opening_position_
            ? std::atan2(-(*opening_position_)[1], -(*opening_position_)[0]) / radians_per_degree
            : yaw + 38.;
        phase_ = Phase::OpeningTurn;
        phase_since_ = now;
    }

    std::optional<std::array<double, 2>> recent_opening_position() const {
        return phase_ == Phase::OpeningTurn && now - opening_position_at_ < 160
            ? opening_position_ : std::nullopt;
    }

    arena::Action step(arena::Action normal) {
        if (phase_ == Phase::Idle) return normal;
        const auto state = state_manager.current_state;
        if (state != STATE_PATROL && state != STATE_TRACK && state != STATE_ATTACK) {
            phase_ = Phase::Idle;
            return normal;
        }
        if (phase_ == Phase::OpeningTurn) return align_opening(normal);
        const auto* edge = sample("edge/body", 2);
        if (!fresh(edge, 60) || !edge->values[0] || !edge->values[1]) {
            phase_ = Phase::Idle;
            return normal;
        }
        if (phase_ == Phase::Reverse) {
            constexpr uint32_t reverse_ms = 180;
            const uint32_t elapsed = now - phase_since_;
            const auto* imu = sample("imu/body", 6);
            if (elapsed < reverse_ms && fresh(imu, 60) &&
                can_reverse(imu->values[2] * .01 * radians_per_degree, reverse_ms - elapsed)) {
                return {-300. / wheel_pwm_limit, -300. / wheel_pwm_limit, normal.lift};
            }
            phase_ = Phase::Turn;
            phase_since_ = now;
        }
        if (now - phase_since_ >= half_turn_ms) {
            phase_ = Phase::Idle;
            return normal;
        }
        return fixed_half_turn(1, normal.lift);
    }

    const char* phase() const {
        switch (phase_) {
            case Phase::Reverse: return "reverse";
            case Phase::Turn: return "turn";
            case Phase::OpeningTurn: return "opening_turn";
            default: return "idle";
        }
    }

private:
    enum class Phase { Idle, Reverse, Turn, OpeningTurn };
    Phase phase_ = Phase::Idle;
    uint32_t phase_since_ = 0;
    double opening_heading_ = 0.;
    uint32_t opening_position_at_ = 0;
    std::optional<std::array<double, 2>> opening_position_;

    arena::Action align_opening(arena::Action normal) {
        const auto* imu = sample("imu/body", 6);
        const uint32_t elapsed = now - phase_since_;
        if (fresh(imu, 60) && elapsed < 520) {
            const double error = std::remainder(opening_heading_ - imu->values[2] * .01, 360.);
            const double yaw_rate = imu->values[5] * .01;
            const auto position = reentry_position();
            if (position) {
                opening_position_ = position;
                opening_position_at_ = now;
            }
            const bool clear = position && std::max(std::abs((*position)[0]), std::abs((*position)[1])) < 1.02;
            if (!clear || std::abs(error) > 12. || std::abs(yaw_rate) > 115.) {
                const double turn = std::clamp(6.0 * error - .43 * yaw_rate, -210., 210.);
                const auto* near_edge = sample("edge/body", 2);
                const bool floor = fresh(near_edge, 60) && near_edge->values[0] && near_edge->values[1];
                const double ramp = std::min(230., 105. + .75 * elapsed);
                const double forward = floor && std::abs(error) < 72. ? ramp : 0.;
                return {(forward - turn) / wheel_pwm_limit, (forward + turn) / wheel_pwm_limit, normal.lift};
            }
        }
        phase_ = Phase::Idle;
        return normal;
    }

    static bool can_reverse(double heading, uint32_t remaining_ms) {
        const auto* rear = sample("laser/fore_aft", 2);
        if (fresh(rear, 80) && rear->values[1] >= 0 && rear->values[1] < 180) return false;
        const auto position = reentry_position();
        if (!position) return false;
        // Include the expected travel for the rest of the retreat and braking.
        const double distance = .045 + .00085 * remaining_ms;
        const std::array<double, 2> target{
            (*position)[0] - distance * std::cos(heading), (*position)[1] - distance * std::sin(heading)};
        return wheels_inside_deck(target, heading);
    }
};

ReentryFinish reentry_finish;

constexpr int block_memory_ms = 420;
std::optional<FriendlyBlock> block_position;
int block_seen_ms = -1, block_frame_ms = -1, block_step_ms = -1;
std::optional<double> block_yaw;
double last_forward_command = 0.;

int friendly_tag_id() { return blue ? 1 : 2; }

// Recover the square plane from its four pixel rays. Opposite corners of a
// square have the same midpoint. The known printed width fixes metric scale.
std::optional<FriendlyBlock> localize_tag(const arena::AprilTag& tag) {
    using Ray = std::array<double, 3>;
    const double focal = 120. / std::tan(std::acos(.79));
    std::array<Ray, 4> rays;
    for (int i = 0; i < 4; ++i)
        rays[i] = {(tag.corners[i][0]-159.5)/focal, (tag.corners[i][1]-119.5)/focal, 1.};
    auto area = [](const Ray& a, const Ray& b, const Ray& c) {
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]);
    };
    const auto& [a,b,c,d] = rays;
    const double det = area(a,b,c);
    if (std::abs(det) < 1e-8) return std::nullopt;
    const double depths[] = {area(d,b,c)/det, -area(a,d,c)/det, area(a,b,d)/det, 1.};
    for (int i = 0; i < 4; ++i) {
        if (depths[i] <= 0.) return std::nullopt;
        for (double& value : rays[i]) value *= depths[i];
    }
    auto difference = [](const Ray& end, const Ray& start) -> Ray {
        return {end[0]-start[0], end[1]-start[1], end[2]-start[2]};
    };
    auto length = [](const Ray& r) { return std::hypot(r[0],r[1],r[2]); };
    const Ray right = difference(b,a), down = difference(d,a);
    const Ray normal{right[1]*down[2]-right[2]*down[1], right[2]*down[0]-right[0]*down[2],
                     right[0]*down[1]-right[1]*down[0]};
    const double normal_length = length(normal);
    if (normal_length < 1e-8) return std::nullopt;
    const double scale = .0975 * 4 / (length(right)+length(down)+length(difference(c,b))+length(difference(c,d)));
    Ray center{};
    for (int j = 0; j < 3; ++j)
        center[j] = .25*scale*(a[j]+b[j]+c[j]+d[j]) + .075*normal[j]/normal_length;
    // Optical +x is right, +y is down, +z is forward. The lens is pitched down 25 degrees.
    return FriendlyBlock{ARENA_CAMERA_FORWARD_M + .9063078*center[2] - .4226183*center[1], -center[0]};
}

void update_friendly_block(int at_ms) {
    const auto* imu = sample("imu/body", 6);
    std::optional<double> yaw;
    if (imu && at_ms - imu->at_ms <= 60) yaw = imu->values[2] * .01 * radians_per_degree;
    const int elapsed_ms = at_ms - block_step_ms;
    if (at_ms - block_seen_ms > block_memory_ms) block_position.reset();
    if (block_position && yaw && block_yaw && elapsed_ms > 0 && elapsed_ms <= 60) {
        // Carry the last camera fix through a brief loss of sight during a turn.
        const double turn = std::remainder(*yaw - *block_yaw, 360. * radians_per_degree);
        const double travel = elapsed_ms * .001 * 2.6 * last_forward_command;
        const double x = block_position->x - travel * std::cos(turn / 2.);
        const double y = block_position->y - travel * std::sin(turn / 2.);
        block_position = FriendlyBlock{x * std::cos(turn) + y * std::sin(turn),
                                       -x * std::sin(turn) + y * std::cos(turn)};
    }
    block_yaw = yaw;
    block_step_ms = at_ms;

    const auto* frame = input.latest("tag/body");
    if (!frame || frame->at_ms <= block_frame_ms || at_ms - frame->at_ms > 60) return;
    block_frame_ms = frame->at_ms;
    if (const auto tag = arena::largest_april_tag(frame, friendly_tag_id())) {
        if (auto estimate = localize_tag(*tag)) {
            block_seen_ms = frame->at_ms;
            block_position = estimate;
        }
    }
}

double block_clearance(FriendlyBlock block, arena::Action drive, double lookahead) {
    // Sweep the chassis and 290 mm blade along the wheel command's forward arc.
    constexpr double half_track = .1083;
    constexpr double block_radius = .1061;
    const double curve = (drive.right - drive.left) / ((drive.left + drive.right) * half_track);
    double clearance = std::numeric_limits<double>::infinity();
    for (int i = 1; i <= 8; ++i) {
        const double travel = lookahead * i / 8.;
        const double heading = travel * curve;
        const double c = std::cos(heading), s = std::sin(heading);
        const double dx = block.x - (std::abs(curve) < 1e-6 ? travel : s / curve);
        const double dy = block.y - (std::abs(curve) < 1e-6 ? 0. : (1. - c) / curve);
        const double x = dx * c + dy * s;
        const double y = -dx * s + dy * c;
        const double front_gap = x - std::clamp(x, -.143, .154);
        const double side_gap = y - std::clamp(y, -.145, .145);
        clearance = std::min(clearance, std::hypot(front_gap, side_gap) - block_radius);
    }
    return clearance;
}

#if ARENA_HALFTIME_GUARD
std::array<double, 2> own_block_start{};
int last_visible_tag_ms = -1000;
#endif

bool regular_drive() {
    const auto state = state_manager.current_state;
    return state == STATE_PATROL || state == STATE_TRACK || state == STATE_ATTACK;
}

bool yellow_edge_detected() {
    const auto* probe = sample("edge_yellow/shovel", 2);
    return fresh(probe, 60) && (probe->values[0] == 0 || probe->values[1] == 0);
}

arena::Action limit_forward(arena::Action action, double limit) {
    const double forward = (action.left + action.right) / 2.;
    if (forward <= limit) return action;
    const double turn = (action.right - action.left) / 2.;
    return {limit - turn, limit + turn, action.lift};
}

#if ARENA_HALFTIME_GUARD
arena::Action limit_tag_push(arena::Action action) {
    if (const auto* tag = input.latest("tag/body"); fresh(tag, 60) && !tag->values.empty()) {
        last_visible_tag_ms = tag->at_ms;
    }
    if (!regular_drive()) return action;
    const int age = int(now) + origin - last_visible_tag_ms;
    const auto* range = sample("laser/fore_aft", 2);
    const bool still_close = fresh(range, 80) && range->values[0] >= 0 && range->values[0] <= 160;
    if (!(state_manager.current_state == STATE_ATTACK && age <= 200) && !(still_close && age <= 500)) {
        return action;
    }
    const double limit = yellow_edge_detected()
        ? ARENA_TAG_EDGE_ATTACK_PWM : ARENA_APRILTAG_ATTACK_PWM;
    return limit_forward(action, limit / wheel_pwm_limit);
}

std::optional<FriendlyBlock> block_at_placement() {
    const auto position = reentry_position();
    if (!position) return std::nullopt;
    const auto* scan = sample("lidar/body", 500);
    const auto* imu = sample("imu/body", 6);
    if (!fresh(imu, 60)) return std::nullopt;
    const double dx = own_block_start[0] - (*position)[0];
    const double dy = own_block_start[1] - (*position)[1];
    if (std::hypot(dx, dy) > .67) return std::nullopt;
    // Use the crew's placement as a hint only while the scan sees a compact
    // object there. The camera still takes priority for blocks that have moved.
    const double angle = *lidar_yaw * radians_per_degree;
    const double x = dx * std::cos(angle) + dy * std::sin(angle) - .00575;
    const double y = -dx * std::sin(angle) + dy * std::cos(angle);
    const double bearing = std::atan2(y, x);
    const double step = .72 * radians_per_degree;
    const double distance = std::hypot(x, y);
    int hits = 0, nearer = 0;
    const int center = int(std::round(bearing / step));
    const int span = int(std::ceil(std::atan2(.15, distance) / step));
    for (int i = center - span; i <= center + span; ++i) {
        const double range = .001 * scan->values[(i + 500) % 500];
        if (range < .045) continue;
        const double turn = i * step;
        if (std::hypot(range * std::cos(turn) - x, range * std::sin(turn) - y) < .135) ++hits;
        else if (range < distance - .135) ++nearer;
    }
    if (hits < 5 || nearer > hits / 2) return std::nullopt;
    const double heading = imu->values[2] * .01 * radians_per_degree;
    return FriendlyBlock{dx * std::cos(heading) + dy * std::sin(heading),
                         -dx * std::sin(heading) + dy * std::cos(heading)};
}

#endif

arena::Action limit_stage_speed(arena::Action action) {
    const double forward = (action.left + action.right) / 2.;
    const bool retreat = forward < 0.;
    if (std::abs(forward) < .01 || (!regular_drive() && state_manager.current_state != STATE_EDGE_ESCAPE) ||
        g_stage_type != STAGE_ON_STAGE) return action;
    const auto* imu = sample("imu/body", 6);
    if (!fresh(imu, 60) || std::abs(imu->values[0]) > 1600 || std::abs(imu->values[1]) > 1600) return action;
    auto position = reentry_position();
    if (!position) position = reentry_finish.recent_opening_position();
    double room = std::numeric_limits<double>::infinity();
    if (position) {
        const double yaw = imu->values[2] * .01 * radians_per_degree;
        const double sign = retreat ? -1. : 1.;
        const std::array<double, 2> direction{sign * std::cos(yaw), sign * std::sin(yaw)};
        for (int i = 0; i < 2; ++i) {
            const double along = std::abs(direction[i]);
            if (along < .25) continue;
            const double extent = .0635 * along + .1083 * std::abs(direction[1-i]);
            const double remaining = 1.18 - extent - std::copysign(1., direction[i]) * (*position)[i];
            room = std::min(room, remaining / along);
        }
        // The scan describes where the car was when the scan was taken.
        const int age = int(now) + origin - lidar_stamp;
        room -= .0024 * age * std::max(0., sign * last_forward_command);
    }
    // A front-probe escape can face inwards after the initial turn. With
    // little space behind the wheels, brake while preserving its steering.
    if (retreat) {
        const double speed = std::clamp((room - .055) / .32, 0., 1.);
        const double correction = std::max(0., -forward - speed);
        return {action.left + correction, action.right + correction, action.lift};
    }
    // Leave the reverse escape to the firmware's close proximity switches.
    double speed = std::clamp((room - .09) / .32, .18, 1.);
    if (yellow_edge_detected()) {
        speed = std::min(speed, ARENA_YELLOW_EDGE_PWM_LIMIT / wheel_pwm_limit);
    }
    return limit_forward(action, speed);
}

class FriendlyBlockEscape {
public:
    arena::Action step(arena::Action aimed) {
        const auto* imu = sample("imu/body", 6);
        const auto* edge = sample("edge/body", 2);
        const auto state = state_manager.current_state;
        if ((state != STATE_PATROL && state != STATE_TRACK && state != STATE_ATTACK) ||
            !fresh(imu, 60) || std::abs(imu->values[0]) > 1600 || std::abs(imu->values[1]) > 1600 ||
            !fresh(edge, 60) || !edge->values[0] || !edge->values[1]) {
            if (phase_ != Phase::Idle) finish();
            return aimed;
        }
        const double yaw = imu->values[2] * .01, yaw_rate = imu->values[5] * .01;
        if (phase_ == Phase::Idle) {
            if (now < retry_at_ || aimed.left + aimed.right <= 0.) return aimed;
            auto block = block_position;
#if ARENA_HALFTIME_GUARD
            if (!block) block = block_at_placement();
#endif
            if (!block || !block_is_in_path(*block, aimed)) return aimed;
            direction_ = block->y > 0. ? -1 : 1;
            reverse_heading_ = yaw;
            reverse_start_ = current_position();
            phase_ = reverse_start_ ? Phase::Reverse : Phase::Brake;
            phase_since_ = now;
        }

        if (phase_ == Phase::Reverse) {
            const auto* rear = sample("laser/fore_aft", 2);
            const auto position = current_position();
            const double c = std::cos(reverse_heading_ * radians_per_degree);
            const double s = std::sin(reverse_heading_ * radians_per_degree);
            if (position && fresh(rear, 80) && rear->values[1] > 180 && now - phase_since_ < 560 &&
                rear_room(*position, c, s) > .10) {
                const double travelled = ((*reverse_start_)[0] - (*position)[0]) * c +
                                         ((*reverse_start_)[1] - (*position)[1]) * s;
                if (travelled < .28) {
                    const double error = std::remainder(reverse_heading_ - yaw, 360.);
                    const double trim = std::clamp(.007 * error - .0007 * yaw_rate, -.10, .10);
                    return {(-.36 - trim) * legacy_pwm_scale, (-.36 + trim) * legacy_pwm_scale, aimed.lift};
                }
            }
            phase_ = Phase::Brake;
            phase_since_ = now;
        }
        if (phase_ == Phase::Brake) {
            if (now - phase_since_ < 100) return {0., 0., aimed.lift};
            phase_ = Phase::Turn;
            phase_since_ = now;
        }

        if (now - phase_since_ >= half_turn_ms) {
            finish();
            return aimed;
        }
        return fixed_half_turn(direction_, aimed.lift);
    }

    const char* phase() const {
        switch (phase_) {
            case Phase::Reverse: return "reverse";
            case Phase::Brake: return "brake";
            case Phase::Turn: return "turn";
            default: return "idle";
        }
    }

private:
    enum class Phase { Idle, Reverse, Brake, Turn };
    using Point = std::array<double, 2>;
    Phase phase_ = Phase::Idle;
    uint32_t phase_since_ = 0, retry_at_ = 0;
    double reverse_heading_ = 0.;
    int direction_ = 1;
    std::optional<Point> reverse_start_, wall_fix_;
    int last_scan_ = -1, wall_fix_ms_ = -1;

    void finish() {
        phase_ = Phase::Idle;
        retry_at_ = now + 500;
    }

    static bool block_is_in_path(FriendlyBlock block, arena::Action aimed) {
        const double forward = (aimed.left + aimed.right) / legacy_pwm_scale;
        if (block.x <= .05 || std::hypot(block.x, block.y) > .62) return false;
        const double lookahead = std::clamp(.15 + .13 * forward, .20, .34);
        return block_clearance(block, aimed, lookahead) <= .015;
    }

    static double rear_room(const Point& position, double c, double s) {
        // Leave room for the chassis to spin on the 2.4 m deck after reversing.
        constexpr double centre_limit = .985;
        const Point backward{-c, -s};
        double room = std::numeric_limits<double>::infinity();
        for (int i = 0; i < 2; ++i) {
            if (std::abs(backward[i]) > .04)
                room = std::min(room, (std::copysign(centre_limit, backward[i]) - position[i]) / backward[i]);
        }
        return room;
    }

    std::optional<Point> current_position() {
        const auto* scan = sample("lidar/body", 500);
        if (fresh(scan, 140) && lidar_yaw && scan->at_ms != last_scan_) {
            last_scan_ = scan->at_ms;
            if (const auto fix = ArenaDrive::locate_from_lidar(scan->values, *lidar_yaw * radians_per_degree)) {
                wall_fix_ = fix;
                wall_fix_ms_ = scan->at_ms;
            }
        }
        return int(now) + origin - wall_fix_ms_ <= 160 ? wall_fix_ : std::nullopt;
    }
};
#endif

VOID WINAPI enter_task(LPVOID parameter) {
    static_cast<Task*>(parameter)->run(nullptr);
    std::exit(3);
}

void tick(int time) {
    now = uint32_t(time - origin);
    for (auto& task : tasks) {
        if (task.due <= now) {
            current_task = &task;
            SwitchToFiber(task.fiber);
        }
    }
}
}

extern "C" {
int htim1 = 0;
void arena_pwm(int channel, int duty) { pwm[channel] = duty; }
uint32_t HAL_GetTick(void) { return now; }
uint32_t osKernelGetTickCount(void) { return now; }
void osDelay(uint32_t duration) {
    current_task->due = now + std::max(1U, duration);
    SwitchToFiber(scheduler);
}

GPIO_PinState HAL_GPIO_ReadPin(int, int pin) {
    if (pin <= 2)
        return value("edge/body", 2, size_t(pin - 1), 0) ? GPIO_PIN_SET : GPIO_PIN_RESET;
    // The firmware's secondary switches have the opposite polarity.
    if (!yellow_edge_enabled) return GPIO_PIN_RESET;
    return value("edge_yellow/shovel", 2, size_t(pin - 3), 0) ? GPIO_PIN_RESET : GPIO_PIN_SET;
}

uint16_t LaserRange_GetDistanceMm(uint8_t index) {
    if (state_manager.current_state == STATE_INIT &&
        index == (blue ? LASER_LEFT : LASER_RIGHT))
        return 45;  // Virtual equivalent of the start-side hand signal.
    int distance = -1;
    if (index == LASER_FRONT || index == LASER_BACK)
        distance = value("laser/fore_aft", 2, index == LASER_FRONT ? 0 : 1);
    if (index == LASER_LEFT || index == LASER_RIGHT)
        distance = value("laser/sides", 2, index == LASER_LEFT ? 0 : 1);
    return uint16_t(std::max(0, distance));
}
void LaserRange_GetAllDistances(uint16_t* output, uint16_t count) {
    for (uint16_t i=0; i<count; ++i) output[i] = LaserRange_GetDistanceMm(uint8_t(i));
}
uint8_t LiDAR_IsScanReady(void) { return lidar_ready; }
void LiDAR_ClearScanReady(void) { lidar_ready = false; }
void LiDAR_GetDistanceArray(uint16_t* output, uint16_t count) {
    const auto* s = sample("lidar/body", 500);
    for (uint16_t i=0; i<count; ++i) {
        // Firmware raw scan 0/125/250/375 is left/rear/right/front.
        // SDK 0/125/250/375 is front/left/rear/right.
        const int sdk_index = (i + 125) % 500;
        output[i] = uint16_t(s ? std::max(0, s->values[sdk_index]) : 0);
    }
}
void LiDAR_GetLiveDistanceArray(uint16_t* output, uint16_t count) { LiDAR_GetDistanceArray(output, count); }
uint8_t Vision_IsOnline(uint32_t timeout) { return fresh(input.latest("tag/body"), timeout); }
uint8_t Vision_GetLatestTag(Vision_Tag* tag) {
    const auto* s = input.latest("tag/body");
    if (!s) return 0;
    const auto detected = arena::largest_april_tag(s);
    int id = detected ? detected->id : -1;
    const auto frame = uint8_t(s->at_ms * 60 / 1000);
#if ARENA_TUNED_DRIVE
    // The desktop controller owns a bypass once the native state enters it.
    // Leave the other tags visible while the same friendly tag cools down.
    if (id == (blue ? 1 : 2) && now < avoid_tag_until) {
        *tag = Vision_Tag{frame, 0, 255, uint32_t(s->at_ms - origin)};
        return 1;
    }
#endif
    *tag = Vision_Tag{frame, uint8_t(id < 0 ? 0 : 3),
                      uint8_t(id < 0 ? 255 : id), uint32_t(s->at_ms - origin)};
    return 1;
}
uint8_t JY901S_IsOnline(uint32_t timeout) { return fresh(sample("imu/body", 6), timeout); }
uint8_t JY901S_GetData(JY901S_Data* data) {
    const auto* s = sample("imu/body", 6);
    if (!s) return 0;
    *data = {};
    // angle[0] is the mounted sensor's nose-up axis on the actual car.
    data->angle[0] = -s->values[1] / 100.f;
    data->angle[1] = s->values[0] / 100.f;
    data->angle[2] = s->values[2] / 100.f;
    data->gyro[0] = -s->values[4] / 100.f;
    data->gyro[1] = s->values[3] / 100.f;
    data->gyro[2] = s->values[5] / 100.f;
    data->valid_mask = 0x06;
    data->update_tick = uint32_t(s->at_ms - origin);
    return 1;
}
float JY901S_GetRollDeg(void) { JY901S_Data d{}; JY901S_GetData(&d); return d.angle[0]; }
float JY901S_GetYawDeg(void) { JY901S_Data d{}; JY901S_GetData(&d); return d.angle[2]; }
void TaskTrainLog_NotifyEnemyHit(void) {}
void TaskTrainLog_NotifyEnemyFound(void) {
#if ARENA_GYRO_TRACK_PWM
    if (target_lidar_stamp != lidar_stamp) {
        target_lidar_stamp = lidar_stamp;
        target_distance = g_enemy_tracker.enemy_info.distance_mm;
        // Pair the bearing with the yaw at acquisition.
        target_heading = lidar_yaw;
        if (target_heading) *target_heading -= g_enemy_tracker.enemy_info.angle_deg;
    }
#endif
}
#if ARENA_GYRO_TRACK_PWM
uint8_t Arena_RecentAprilTag(void);

uint8_t Arena_OnClimbSlope(void) {
    const auto* imu = sample("imu/body", 6);
    // The rear ramp lifts first during the reverse climb. A large roll or
    // pitch beyond the ramp's working range can indicate a different impact.
    return fresh(imu, 60) && std::abs(imu->values[0]) < 2200 &&
           imu->values[1] > 800 && imu->values[1] < 3800;
}

uint8_t Arena_AtClimbLip(void) {
    const auto* imu = sample("imu/body", 6);
    return fresh(imu, 60) && std::abs(imu->values[0]) < 1600 &&
           imu->values[1] >= 400 && imu->values[1] < 3600;
}

uint8_t Arena_DeckSupported(void) {
    const auto* imu = sample("imu/body", 6);
    const auto* edge = sample("edge/body", 2);
    if (!fresh(imu, 60) || !fresh(edge, 60) || !edge->values[0] || !edge->values[1] ||
        std::abs(imu->values[0]) > 800 || std::abs(imu->values[1]) > 800) return 0;
    // Require all four wheel centres to be within the deck, with margin for
    // scan error and movement since the last scan.
    const auto position = reentry_position();
    return position && wheels_inside_deck(*position, imu->values[2] * .01 * radians_per_degree);
}

void Arena_StartReentryFinish(void) { reentry_finish.start(); }
void Arena_StartOpeningTurn(void) { reentry_finish.start_opening_turn(); }

uint8_t Arena_IsFriendlyBlockSegment(float bearing_deg, uint16_t range_mm, uint16_t width_mm) {
    const auto& block = block_position;
    if (!block || width_mm > 205) return 0;
    const double angle = -bearing_deg * radians_per_degree;
    const double x = block->x - .00575, y = block->y; // lidar sits ahead of the chassis centre
    const double along = x * std::cos(angle) + y * std::sin(angle) - range_mm * .001;
    const double across = y * std::cos(angle) - x * std::sin(angle);
    return std::abs(across) <= .075 && along >= .025 && along <= .125;
}

#if ARENA_SPARSE_LIDAR
uint8_t Arena_ConfirmCloseFrontTarget(EnemyInfo* candidate) {
    if (!regular_drive() || g_stage_type != STAGE_ON_STAGE) return 0U;
    const auto* imu = sample("imu/body", 6);
    const auto* edge = sample("edge/body", 2);
    const auto* range = sample("laser/fore_aft", 2);
    const auto* scan = sample("lidar/body", 500);
    const auto* tag = input.latest("tag/body");
    if (!fresh(imu, 60) || imu->values[1] >= -150 || imu->values[1] < -500 ||
        std::abs(imu->values[0]) > 1200 || !fresh(edge, 60) ||
        edge->values[0] != 1 || edge->values[1] != 1 || !fresh(range, 60) ||
        !fresh(scan, 110) || (fresh(tag, 70) && !tag->values.empty())) return 0U;
    const int front = range->values[0];
    if (front < 18 || front > 140) return 0U;

    // Both instruments must see the same close obstacle in front of the nose.
    // The single-point laser is about 100 mm ahead of the lidar axis.
    const int expected = front + 100;
    const int center = scan->values[0];
    if (center < 75 || std::abs(center - expected) > 60) return 0U;
    int count = 0;
    for (int i = -30; i <= 30; ++i) {
        const int distance = scan->values[(i + 500) % 500];
        if (distance >= 75 && std::abs(distance - expected) <= 60) ++count;
    }
    if (count < 20) return 0U;
    *candidate = EnemyInfo{1, 0, static_cast<uint16_t>(center), 0U, static_cast<uint16_t>(count)};
    return 1U;
}
#endif

uint8_t Arena_ConfirmTrackTarget(EnemyInfo* candidate) {
    const int age = target_age();
    const bool has_lock = g_enemy_tracker.enemy_info.is_found && target_heading && lidar_yaw &&
                          age <= target_hold_ms;
    const bool close_lock = has_lock && target_distance > 0 && target_distance <= 780;
    const double max_angle_change = (close_lock ? 38. : 20.) + .18 * age;
    const double max_range_change = (close_lock ? 240. : 180.) + 2.6 * age;
    double best = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < g_track_enemy_debug.segment_count; ++i) {
        const auto& segment = g_track_enemy_debug.segments[i];
        if (!segment.accepted) continue;
        if (!has_lock) {
            // A full car-sized silhouette can lock on one scan; allow wider chord
            // and relaxed single-side jump at close range so dogfights re-lock immediately.
            if (segment.center_index == candidate->center_index) {
                const bool close_seg = segment.min_distance_mm > 0 && segment.min_distance_mm <= 750;
                if (close_seg) {
                    return segment.point_count >= 10 && segment.width_mm >= 170 && segment.width_mm <= 520 &&
                           (segment.left_jump_mm >= 350 || segment.right_jump_mm >= 350);
                }
                return segment.point_count >= 10 && segment.width_mm >= 215 && segment.width_mm <= 400 &&
                       segment.left_jump_mm >= 700 && segment.right_jump_mm >= 700;
            }
            continue;
        }
        const double heading = *lidar_yaw - segment.center_angle_deg;
        const double angle_change = std::abs(std::remainder(heading - *target_heading, 360.));
        const int range_change = std::abs(int(segment.min_distance_mm) - int(target_distance));
        if (angle_change > max_angle_change || range_change > max_range_change) continue;
        const double cost = angle_change + .025 * range_change;
        if (cost >= best) continue;
        best = cost;
        *candidate = EnemyInfo{1, segment.center_angle_deg, segment.min_distance_mm,
                               segment.center_index, segment.point_count};
    }
    return std::isfinite(best);
}

int16_t Arena_TrackAngle(void) {
    const auto error = track_error();
    return error ? int16_t(std::lround(-*error)) : g_enemy_tracker.enemy_info.angle_deg;
}

uint8_t Arena_TrackHeadingSettled(void) {
    if (!g_enemy_tracker.last_update_found || target_age() > target_fresh_ms) return 0;
    const auto error = track_error();
    if (!error) return 1;
    const double yaw_rate = sample("imu/body", 6)->values[5] * .01;
    const bool close = target_distance > 0 && target_distance <= 780;
    const double max_rate = close ? 240. : 150.;
    const double lead = close ? .045 : .055;
    const double tol = close ? 18. : 16.;
    return std::abs(yaw_rate) <= max_rate && std::abs(*error - lead * yaw_rate) <= tol;
}
#endif

uint8_t Arena_StageModel_Predict(const int16_t* features);
uint8_t StageModel_Predict(const int16_t* features) {
    ++stage_evaluations;
    return Arena_StageModel_Predict(features);
}
#if ARENA_DANGER_MODEL
uint8_t Arena_DangerModel_Predict(const int16_t* features);
uint8_t DangerModel_Predict(const int16_t* features) {
    ++danger_evaluations;
    return Arena_DangerModel_Predict(features);
}
#endif
}

struct Firmware {
    bool individual_probes = false;
#if ARENA_TUNED_DRIVE
    ArenaDrive drive{yellow_edge_enabled};
    CarState previous_state = STATE_INIT;
#endif
#if ARENA_GYRO_TRACK_PWM
    FriendlyBlockEscape block_escape;
    std::optional<double> opening_climb_yaw;

    // Hold initial heading during the opening reverse climb (STATE_INIT) so
    // lip-contact asymmetry never steers Starship sideways off the stage edge
    // in tight corner layouts (such as Layout B).
    arena::Action stabilize_opening_climb(arena::Action requested) {
        if (state_manager.current_state != STATE_INIT) {
            opening_climb_yaw.reset();
            return requested;
        }
        if (requested.left >= -0.05 || requested.right >= -0.05 ||
            std::abs(requested.left - requested.right) > 0.02) {
            return requested;
        }
        const auto* imu = sample("imu/body", 6);
        if (!fresh(imu, 60)) return requested;
        const double yaw = imu->values[2] * .01;
        const double yaw_rate = imu->values[5] * .01;
        if (!opening_climb_yaw) opening_climb_yaw = yaw;
        const double error = std::remainder(*opening_climb_yaw - yaw, 360.);
#if ARENA_OPENING_REVERSE_PWM
        // Small corrections unload one rear wheel just as the skid crosses the lip.
        if (std::abs(error) <= 10.) return requested;
#endif
        const double turn = std::clamp(8.5 * error - .45 * yaw_rate, -240., 240.) / wheel_pwm_limit;
        const double base = (requested.left + requested.right) * .5;
        return {std::clamp(base - turn, -1., 0.), std::clamp(base + turn, -1., 0.), requested.lift};
    }

    arena::Action track_with_gyro(arena::Action requested) {
        const auto state = state_manager.current_state;
        const bool tracking = state == STATE_TRACK;
        if ((!tracking && state != STATE_ATTACK) || requested.left + requested.right <= 0.) {
            return requested;
        }
        const double requested_forward = (requested.left + requested.right) * wheel_pwm_limit / 2.;
        const bool handling_tag = !tracking && Arena_RecentAprilTag();
        double speed_limit = handling_tag ? ARENA_APRILTAG_ATTACK_PWM : wheel_pwm_limit;
        if (yellow_edge_detected()) {
            speed_limit = handling_tag ? ARENA_TAG_EDGE_ATTACK_PWM : ARENA_YELLOW_EDGE_PWM_LIMIT;
        }
        const auto error = track_error();
        if (!error) {
            if (requested_forward <= speed_limit) return requested;
            const double turn = (requested.right - requested.left) / 2.;
            const double forward = speed_limit / wheel_pwm_limit;
            return {forward - turn, forward + turn, requested.lift};
        }

        const double yaw_rate = sample("imu/body", 6)->values[5] * .01;
        const double abs_err = std::abs(*error);
        const bool close = target_distance > 0 && target_distance <= 780;
        const double wide = tracking
            ? std::clamp((abs_err - (close ? 10. : 14.)) / (close ? 28. : 34.), 0., 1.)
            : 0.;
        const double gain_scale = tracking ? ARENA_GYRO_TRACK_PWM / 300. : 1.;
        const double kp = tracking ? (10.5 + 7.5 * wide) * gain_scale : 13.5;
        const double kd = tracking ? (.48 - .30 * wide) * gain_scale : .55;

        double forward = requested_forward;
        if (tracking) {
            if (close && abs_err <= 18.) {
                // Close-range lunge: drive hard into the opponent as soon as nose is near-aligned.
                forward = std::max(double(ARENA_GYRO_TRACK_PWM), 620. - 16. * abs_err);
            } else {
                // Drop forward speed during large-angle slews so Starship pivots sharply in place
                // instead of orbiting wide around a close-range opponent.
                const double pivot_forward = close ? 40. : 90.;
                forward = ARENA_GYRO_TRACK_PWM - (ARENA_GYRO_TRACK_PWM - pivot_forward) * wide;
            }
        }
        if (!g_enemy_tracker.last_update_found || target_age() > target_fresh_ms) {
            forward = std::min(forward, double(tracking ? ARENA_TRACK_STALE_PWM : ARENA_ATTACK_STALE_PWM));
        }
        forward = std::min(forward, speed_limit);

        // Allow strong counter-rotation (down to -620 PWM inner wheel) for fast tracking pivots
        // and tight close-range steering without letting stale-forward caps choke turn authority.
        const double inner_floor = tracking ? (40. - 660. * wide) : (close ? -120. : 0.);
        const double limit = std::max(0., std::min(forward - inner_floor, wheel_pwm_limit));
        double turn = std::clamp(kp * *error - kd * yaw_rate, -limit, limit);
        if (abs_err <= 1.5 && std::abs(yaw_rate) <= 12.) turn = 0.;
        forward = std::min(forward, wheel_pwm_limit - std::abs(turn));
        return {std::clamp((forward - turn) / wheel_pwm_limit, -1., 1.),
                std::clamp((forward + turn) / wheel_pwm_limit, -1., 1.), requested.lift};
    }
#endif

    void init(const arena::Config& config) {
        origin = next_tick = config.started_ms;
        blue = config.team == "blue";
        individual_probes = std::find(config.sensor_ids.begin(), config.sensor_ids.end(),
                                      "edge/front_left") != config.sensor_ids.end();
#if ARENA_HALFTIME_GUARD
        const double side = blue ? 1. : -1.;
        own_block_start = {-side * config.inward_m, side * config.lateral_m};
#endif
#if ARENA_TUNED_DRIVE
        drive.set_team(config.team);
#endif
        trace_decisions = GetEnvironmentVariableW(L"ARENA_FIRMWARE_TRACE", nullptr, 0) > 0;
        scheduler = ConvertThreadToFiber(nullptr);
        if (!scheduler) std::exit(2);
        for (auto& task : tasks) {
            task.fiber = CreateFiber(0, enter_task, &task);
            if (!task.fiber) std::exit(2);
        }
        Motor_Init();
    }

    arena::Action step(const arena::Observation& observation) {
        // Run tasks between exchanges against the previously delivered inputs.
        for (; next_tick < observation.now_ms; ++next_tick) tick(next_tick);
        input = observation;
        join_probes("edge/body", "edge/front_left", "edge/front_right", 0);
        join_probes("edge_yellow/shovel", "edge_yellow/front_left", "edge_yellow/front_right", 0);
        join_probes("laser/fore_aft", "laser/front", "laser/rear", -1);
        join_probes("laser/sides", "laser/left", "laser/right", -1);
#if ARENA_GYRO_TRACK_PWM
        update_friendly_block(observation.now_ms);
#endif
        if (const auto* s = sample("lidar/body", 500); s && s->at_ms != lidar_stamp) {
            lidar_ready = true;
            lidar_stamp = s->at_ms;
#if ARENA_GYRO_TRACK_PWM
            const auto* imu = sample("imu/body", 6);
            lidar_yaw.reset();
            if (imu && imu->at_ms == lidar_stamp) lidar_yaw = imu->values[2] * .01;
#endif
        }
        tick(next_tick++);
        const arena::Action requested{(pwm[0]-pwm[1])/wheel_pwm_limit, (pwm[2]-pwm[3])/wheel_pwm_limit, 0.};
#if ARENA_TUNED_DRIVE
        if (state_manager.current_state == STATE_AVOID_FRIENDLY_BLOCK && previous_state != STATE_AVOID_FRIENDLY_BLOCK) {
            avoid_tag_until = now + 1750;
        }
        previous_state = state_manager.current_state;
        const arena::Action action = drive.step(observation, requested, state_manager.current_state);
#elif ARENA_GYRO_TRACK_PWM
        const arena::Action aimed = reentry_finish.step(track_with_gyro(stabilize_opening_climb(requested)));
#if ARENA_HALFTIME_GUARD
        const arena::Action action = limit_stage_speed(limit_tag_push(block_escape.step(aimed)));
#else
        const arena::Action action = limit_stage_speed(block_escape.step(aimed));
#endif
        last_forward_command = (action.left + action.right) / (2. * legacy_pwm_scale);
#else
        const arena::Action action = requested;
#endif
        if (trace_decisions) {
            std::fprintf(stderr,
                         "{\"ms\":%d,\"state\":%u,\"stage\":%u,\"stage_model_label\":%u,"
                         "\"stage_features_valid\":%u,\"stage_skip\":%u,\"danger_model_label\":%u,"
                         "\"slowdown\":%u,\"stage_evaluations\":%u,\"danger_evaluations\":%u,"
                         "\"state_enter_ms\":%u,\"edge_type\":%u,\"edge_suppressed\":%u",
                         observation.now_ms, unsigned(state_manager.current_state),
                         unsigned(g_stage_type), unsigned(g_stage_debug_info.model_label),
                         unsigned(g_stage_debug_info.model_feature_valid),
                         unsigned(g_stage_debug_info.skip_reason), unsigned(g_danger_model_label),
                         unsigned(g_danger_slowdown_active), stage_evaluations, danger_evaluations,
                         unsigned(origin + state_manager.state_enter_tick), unsigned(edge_danger_type),
                         unsigned(TaskDanger_IsEdgeProtectionSuppressed()));
#if ARENA_TUNED_DRIVE
            std::fprintf(stderr, ",\"drive_mode\":\"%s\"", drive.mode());
#endif
#if ARENA_GYRO_TRACK_PWM
            std::fprintf(stderr, ",\"track_scans\":%u,\"target_scan_ms\":%d,\"aim_deg\":%d",
                         unsigned(g_track_enemy_debug.update_count), target_lidar_stamp, int(Arena_TrackAngle()));
            std::fprintf(stderr, ",\"friendly_block_steer\":%u",
                         unsigned(action.left != aimed.left || action.right != aimed.right));
            std::fprintf(stderr, ",\"friendly_block_phase\":\"%s\"", block_escape.phase());
            std::fprintf(stderr, ",\"reentry_finish\":\"%s\"", reentry_finish.phase());
            std::fprintf(stderr, ",\"yellow_edge_detected\":%u", unsigned(yellow_edge_detected()));
#endif
            std::fprintf(stderr, ",\"track_snapshot\":%u,\"track_reject\":%u,\"target_tick\":%u,"
                         "\"target_index\":%u,\"target_mm\":%u",
                         unsigned(g_track_enemy_debug.snapshot_ok), unsigned(g_track_enemy_debug.last_reject_reason),
                         unsigned(g_enemy_tracker.update_tick), unsigned(g_enemy_tracker.enemy_info.center_index),
                         unsigned(g_enemy_tracker.enemy_info.distance_mm));
            std::fprintf(stderr, ",\"requested_pwm\":[%.3f,%.3f],\"output_pwm\":[%.3f,%.3f]",
                         requested.left * wheel_pwm_limit, requested.right * wheel_pwm_limit,
                         action.left * wheel_pwm_limit, action.right * wheel_pwm_limit);
            std::fputs("}\n", stderr);
        }
        if (!individual_probes) return action;
        // The CAD preset supplies this PWM scale in the drive model. The public
        // entrant interface takes the duty directly, so put the scale here.
        const double duty = wheel_pwm_limit / 1000.;
        return {std::clamp(action.left, -1., 1.) * duty,
                std::clamp(action.right, -1., 1.) * duty, action.lift};
    }

    ~Firmware() {
        for (const auto& task : tasks) if (task.fiber) DeleteFiber(task.fiber);
        if (scheduler) ConvertFiberToThread();
    }
};

int main() {
    Firmware bot;
    return arena::run(bot);
}
