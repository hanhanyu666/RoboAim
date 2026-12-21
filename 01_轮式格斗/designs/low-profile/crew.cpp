#include "crew_pose_history.hpp"
#include <cmath>

namespace {
class LowProfileCrew {
    int still_since = -1;
    int inverted_since = -1;
    int resets_used = 0;
    int last_reset_ms = -30000;
    arena::CrewPoseHistory poses;

    static bool is_inverted(const arena::CrewObservation& obs) {
        if (!obs.own_attitude) return false;
        return std::abs(obs.own_attitude->roll_deg) >= 85.0 ||
               std::abs(obs.own_attitude->pitch_deg) >= 85.0;
    }

public:
    void init(const std::string&) {}

    arena::CrewAction step(const arena::CrewObservation& obs) {
        using arena::CrewAction;
        using arena::VehicleState;

        const bool stationary = poses.stationary(obs);
        const auto state = obs.own_vehicle_state;
        if (state == VehicleState::waiting_start) return CrewAction::start;
        if (state == VehicleState::resetting) {
            still_since = -1;
            inverted_since = -1;
            return CrewAction::wait;
        }

        const bool inverted = is_inverted(obs);
        if (inverted) {
            if (inverted_since < 0) inverted_since = obs.now_ms;
        } else {
            inverted_since = -1;
        }

        const bool stuck_off_stage = !obs.own_on_stage && obs.opponent_on_stage &&
            stationary && obs.occupant == arena::Occupant::opponent;
        if (stuck_off_stage) {
            if (still_since < 0) still_since = obs.now_ms;
        } else {
            still_since = -1;
        }

        // Trigger quickly when confirmed capsized (using public own_attitude),
        // or after 5.5 s when upright but immobilized off-stage.
        const bool confirmed_capsize = inverted && (obs.now_ms - inverted_since >= 1800);
        const bool confirmed_stuck = stuck_off_stage && (obs.now_ms - still_since >= 5500);
        const bool need_reset = confirmed_capsize || confirmed_stuck;

        if (!need_reset) {
            if (obs.own_reset_pending) return CrewAction::cancel_reset;
            return CrewAction::wait;
        }

        if (state == VehicleState::reset_approved) {
            ++resets_used;
            last_reset_ms = obs.now_ms;
            still_since = -1;
            inverted_since = -1;
            return CrewAction::restart;
        }

        if (state != VehicleState::running) return CrewAction::wait;
        if (resets_used >= 2 || obs.now_ms - last_reset_ms < 20000) return CrewAction::wait;

        // Economic check: only pay reset_cost (3 pts) if enough time remains to recover
        // more than the reset cost, and we aren't already guaranteed to win by sitting still.
        const int service_and_climb_ms = 5500;
        const int recoverable_ms = obs.remaining_ms - service_and_climb_ms;
        const int min_periods = confirmed_capsize ? obs.reset_cost : (obs.reset_cost + 1);
        if (recoverable_ms < min_periods * obs.occupation_period_ms) return CrewAction::wait;

        const int conceded_occ = (obs.occupation_ms + obs.remaining_ms) / obs.occupation_period_ms -
                                 obs.occupation_ms / obs.occupation_period_ms;
        if (obs.own_score > obs.opponent_score + conceded_occ + 1) return CrewAction::wait;

        return CrewAction::request_reset;
    }
};
}

int main() {
    LowProfileCrew crew;
    return arena::run_crew(crew);
}
