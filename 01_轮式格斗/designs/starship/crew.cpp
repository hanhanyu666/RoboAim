#include "crew_pose_history.hpp"

struct StarshipCrew {
    arena::CrewPoseHistory poses;
    int still_since = -1;
    int last_request = -10000;

    void init(const std::string&) {}
    arena::BlockPlacement place_block(arena::BlockPlacement suggested) { return suggested; }
    arena::StartPose place_start(arena::StartPose suggested) { return suggested; }

    arena::CrewAction step(const arena::CrewObservation& o) {
        using arena::CrewAction;
        using arena::VehicleState;
        const bool stationary = poses.stationary(o);
        if (o.own_vehicle_state == VehicleState::waiting_start) {
            still_since = -1;
            return CrewAction::start;
        }
        if (o.own_on_stage || !o.opponent_on_stage || !stationary) {
            still_since = -1;
            if (o.own_vehicle_state == VehicleState::reset_requested ||
                o.own_vehicle_state == VehicleState::reset_approved) return CrewAction::cancel_reset;
            return CrewAction::wait;
        }
        if (o.own_vehicle_state == VehicleState::reset_approved) return CrewAction::restart;
        if (o.own_vehicle_state != VehicleState::running) return CrewAction::wait;
        if (still_since < 0) still_since = o.now_ms;
        if (o.own_reset_pending || o.now_ms - still_since < 2700 ||
            o.now_ms - last_request < 10000 || o.remaining_ms <= 20000) return CrewAction::wait;

        const int period = o.occupation_period_ms;
        const int conceded = o.occupant == arena::Occupant::opponent
            ? (o.occupation_ms + o.remaining_ms) / period - o.occupation_ms / period : 0;
        if (o.own_score > o.opponent_score + conceded) return CrewAction::wait;
        last_request = o.now_ms;
        return CrewAction::request_reset;
    }
};

int main() { return arena::run_crew(StarshipCrew{}); }
