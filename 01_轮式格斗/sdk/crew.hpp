#pragma once
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>

namespace arena {
enum class Occupant { none = 0, own = 1, opponent = 2 };
enum class CrewAction { wait = 0, request_reset, start, restart, force_reset, cancel_reset };
enum class VehicleState { waiting_start = 0, running, reset_requested, reset_approved, resetting };

struct BlockPlacement {
    double inward_m, lateral_m;
};

struct StartPose {
    double inward_m, lateral_m, heading_deg;
};

struct CrewAttitude {
    double roll_deg, pitch_deg, yaw_deg;
};

struct CrewPosition {
    double x_m, y_m, z_m;
};

struct CrewDriveCommand {
    double left, right;
};

struct CrewObservation {
    int now_ms, remaining_ms;
    int own_score, opponent_score;
    bool own_on_stage, opponent_on_stage;
    Occupant occupant;
    int occupation_ms, occupation_period_ms;
    int reset_cost;
    bool own_reset_pending;
    bool neutral_block_remaining, own_block_remaining, opponent_block_remaining;
    VehicleState own_vehicle_state = VehicleState::running;
    int reset_remaining_ms = 0;
    std::optional<CrewAttitude> own_attitude;
    std::optional<CrewPosition> own_position, opponent_position;
    std::optional<CrewAttitude> opponent_attitude;
    std::optional<CrewDriveCommand> own_command, opponent_command;
};

namespace detail {
template<class T, class = void> struct HasPlacement : std::false_type {};
template<class T> struct HasPlacement<T, std::void_t<decltype(
    std::declval<T&>().place_block(std::declval<BlockPlacement>()))>> : std::true_type {};
template<class T, class = void> struct HasStartPose : std::false_type {};
template<class T> struct HasStartPose<T, std::void_t<decltype(
    std::declval<T&>().place_start(std::declval<StartPose>()))>> : std::true_type {};

template<class T>
bool read_triplet(std::istream& row, double scale, std::optional<T>& sample) {
    int present, a, b, c;
    if (!(row >> present >> a >> b >> c) || present < 0 || present > 1) return false;
    if (present) sample = T{a * scale, b * scale, c * scale};
    return true;
}

inline bool read_drive_command(std::istream& row, std::optional<CrewDriveCommand>& command) {
    int present, left, right;
    if (!(row >> present >> left >> right) || present < 0 || present > 1) return false;
    if (present) command = CrewDriveCommand{left * 1e-6, right * 1e-6};
    return true;
}
}

template<class Crew>
int run_crew(Crew& crew) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string command, team, line;
    if (!std::getline(std::cin, line)) return 1;
    std::istringstream init(line);
    if (!(init >> command >> team) || command != "CREW_INIT" ||
        (team != "blue" && team != "yellow") || (init >> command)) return 1;
    crew.init(team);
    using Decision = decltype(crew.step(std::declval<const CrewObservation&>()));
    constexpr bool current = std::is_same_v<Decision, CrewAction>;
    constexpr bool start_pose = detail::HasStartPose<Crew>::value;
    static_assert(current || std::is_same_v<Decision, bool>, "crew.step must return CrewAction or legacy bool");
    static_assert(current || !start_pose, "crew.place_start requires crew.step to return CrewAction");
    std::cout << (current ? "READY 5\n" : "READY\n") << std::flush;

    while (std::getline(std::cin, line)) {
        std::istringstream row(line);
        if (!(row >> command)) return 2;
        if constexpr (current) {
            if (command == "CREW_START_POSE") {
                StartPose pose{};
                if (!(row >> pose.inward_m >> pose.lateral_m >> pose.heading_deg) || (row >> command)) return 2;
                if constexpr (start_pose) {
                    pose = crew.place_start(pose);
                    std::cout << std::setprecision(17) << "START_POSE " << pose.inward_m << ' '
                              << pose.lateral_m << ' ' << pose.heading_deg << '\n' << std::flush;
                } else {
                    std::cout << "START_POSE DEFAULT\n" << std::flush;
                }
                continue;
            }
            if (command == "CREW_PLACE") {
                BlockPlacement placement{};
                if (!(row >> placement.inward_m >> placement.lateral_m) || (row >> command)) return 2;
                if constexpr (detail::HasPlacement<Crew>::value) {
                    placement = crew.place_block(placement);
                    std::cout << std::setprecision(17) << "PLACE " << placement.inward_m << ' '
                              << placement.lateral_m << '\n' << std::flush;
                } else {
                    std::cout << "PLACE DEFAULT\n" << std::flush;
                }
                continue;
            }
        }
        CrewObservation observation{};
        int owner;
        if (command != "CREW_STEP" || !(row >> observation.now_ms >> observation.remaining_ms
                  >> observation.own_score >> observation.opponent_score
                  >> observation.own_on_stage >> observation.opponent_on_stage >> owner
                  >> observation.occupation_ms >> observation.occupation_period_ms >> observation.reset_cost
                  >> observation.own_reset_pending)) return 2;
        if constexpr (!current) {
            int reserved_own, reserved_opponent;
            if (!(row >> reserved_own >> reserved_opponent)) return 2;
        }
        if (!(row >> observation.neutral_block_remaining >> observation.own_block_remaining
                  >> observation.opponent_block_remaining)) return 2;
        if constexpr (current) {
            int state;
            if (!(row >> state >> observation.reset_remaining_ms) || state < 0 || state > 4) return 2;
            observation.own_vehicle_state = static_cast<VehicleState>(state);
            if (!detail::read_triplet(row, .01, observation.own_attitude) ||
                !detail::read_triplet(row, 1e-6, observation.own_position) ||
                !detail::read_triplet(row, 1e-6, observation.opponent_position) ||
                !detail::read_triplet(row, .01, observation.opponent_attitude) ||
                !detail::read_drive_command(row, observation.own_command) ||
                !detail::read_drive_command(row, observation.opponent_command)) return 2;
        }
        if (row >> command) return 2;
        observation.occupant = static_cast<Occupant>(owner);
        if constexpr (current) {
            const char* actions[] = {"WAIT", "REQUEST_RESET", "START", "RESTART", "FORCE_RESET", "CANCEL_RESET"};
            const int action = static_cast<int>(crew.step(observation));
            if (action < 0 || action >= 6) return 3;
            std::cout << "CREW_ACTION " << actions[action] << '\n' << std::flush;
        } else {
            std::cout << "RESET " << int(crew.step(observation)) << '\n' << std::flush;
        }
    }
    return 0;
}
}
