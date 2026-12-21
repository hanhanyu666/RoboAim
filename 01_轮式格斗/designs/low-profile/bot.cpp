#include "observations.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace {
using namespace low_profile;

arena::Action drive(int speed, int turn = 0) {
    return {std::clamp((speed - turn) * .01, -1., 1.),
            std::clamp((speed + turn) * .01, -1., 1.), 0.};
}

double heading_error(double target, double yaw) {
    return std::remainder(target - yaw, 360.);
}

// Closed-loop velocity-capped forward governor using rear wheel encoders:
// exerts high push torque (up to max_pwm) when pushing an opponent at low speed,
// yet cuts PWM sharply as wheel speed approaches target_rpm so we NEVER surge
// and slide off the cliff when an opponent drops!
int govern_forward(int target_rpm, int max_pwm, bool has_enc, double v_rpm) {
    if (!has_enc) return std::min(max_pwm, target_rpm / 10);
    const double ff = target_rpm * 0.10;
    const double err = target_rpm - v_rpm;
    return std::clamp(static_cast<int>(std::lround(ff + 0.30 * err)), 0, max_pwm);
}

// Closed-loop velocity-capped reverse governor for edge retreats:
// stops forward velocity decisively without catapulting backward at -800 RPM
// off the opposite or adjacent corner cliff!
int govern_reverse(int target_rpm, int max_pwm, bool has_enc, double v_rpm) {
    if (!has_enc) return -std::min(max_pwm, target_rpm / 10);
    const double desired = -static_cast<double>(target_rpm);
    const double ff = desired * 0.10;
    const double err = desired - v_rpm;
    return std::clamp(static_cast<int>(std::lround(ff + 0.30 * err)), -max_pwm, 24);
}

// Dual-layer GP2Y0A02YK0F infrared perception, with front and rear upper probes on each side.
// On the stage, idle readings are ~7944; targets within ~0.68 m read >= 18500.
// In the 70 cm floor lane, the 60 mm stage fascia triggers low >= 21500 while high <= 18500.
class InfraredRing {
    enum Probe {
        front_low, front_high, rear_low, rear_high,
        left_low, left_high, right_low, right_high,
        diag_left, diag_right, left_high_rear, right_high_rear
    };

    static constexpr std::array<const char*, 12> ids{
        "adc/front_low", "adc/front",
        "adc/rear_low", "adc/rear",
        "adc/side_left", "adc/side_left_high",
        "adc/side_right", "adc/side_right_high",
        "adc/front_left", "adc/front_right",
        "adc/side_left_high_rear", "adc/side_right_high_rear"
    };

    struct Channel {
        int value = 0;
        int at = -1;
        int jump_at = -1;
    };
    std::array<Channel, ids.size()> ch{};

    int raw(Probe p) const { return ch[p].value; }
    int pair_max(Probe low) const { return std::max(ch[low].value, ch[low + 1].value); }
    // The upright side probes fan over the deck and can read about 38k on open
    // ground. Reserve their stronger near-field returns for stage-lip detection.
    static constexpr int SIDE_LIP_MIN = 44000;

    int face_high(std::size_t face) const {
        const int high = ch[2 * face + 1].value;
        if (face == 2) return left_h();
        if (face == 3) return right_h();
        return high;
    }

    bool face_lip(std::size_t face) const {
        const int low = ch[2 * face].value;
        const int high = face_high(face);
        const int lip_min = face >= 2 ? SIDE_LIP_MIN : 21500;
        return low >= lip_min && high > 0 && high <= 18500 && (low - high) >= 11500;
    }

    bool face_wall(std::size_t face) const {
        if (face == 2) return std::min(left_h_front(), left_h_rear()) >= 21000;
        if (face == 3) return std::min(right_h_front(), right_h_rear()) >= 21000;
        const int low = ch[2 * face].value;
        const int high = face_high(face);
        if (low > 0 && high > 0) return std::min(low, high) >= 24000;
        // Single-channel failover if the low sensor was damaged in combat.
        return high >= 24000;
    }

public:
    void update(const arena::Observation& obs) {
        for (std::size_t i = 0; i < ids.size(); ++i) {
            auto& c = ch[i];
            const auto it = obs.sensors.find(ids[i]);
            if (it == obs.sensors.end() || it->second.empty() ||
                obs.now_ms - it->second.back().at_ms > 65) {
                c.value = 0;
                c.jump_at = -1;
                continue;
            }
            for (const auto& row : it->second) {
                if (row.at_ms <= c.at || row.values.size() != 1) continue;
                c.at = row.at_ms;
                const int next = row.values[0];
                if (std::abs(next - c.value) > 5500) {
                    if (c.jump_at < 0) c.jump_at = row.at_ms;
                    if (row.at_ms - c.jump_at < 5) continue;
                }
                c.value = next;
                c.jump_at = -1;
            }
        }
    }

    int front() const { return pair_max(front_low); }
    int front_l() const { return raw(front_low); }
    int front_h() const { return raw(front_high); }
    int rear() const { return pair_max(rear_low); }
    int rear_l() const { return raw(rear_low); }
    int rear_h() const { return raw(rear_high); }
    int left() const { return left_h(); }
    int left_h() const { return std::max(left_h_front(), left_h_rear()); }
    int left_h_front() const { return raw(left_high); }
    int left_h_rear() const { return raw(left_high_rear); }
    int right() const { return right_h(); }
    int right_h() const { return std::max(right_h_front(), right_h_rear()); }
    int right_h_front() const { return raw(right_high); }
    int right_h_rear() const { return raw(right_high_rear); }
    int fl() const { return raw(diag_left); }
    int fr() const { return raw(diag_right); }

    bool sees_deck_edge_to_side() const {
        const int left = raw(left_low), right = raw(right_low);
        // The upright low probe no longer sees only the deck on the side
        // that overhangs the lip. The other side still reads level deck.
        return (left > 0 && left <= 30000 && right >= 33000) ||
               (right > 0 && right <= 30000 && left >= 33000);
    }

    bool front_lip() const { return face_lip(0); }
    bool rear_lip() const { return face_lip(1); }
    // Used ONLY during off-stage recovery: when squared against the outer wall, an opponent
    // standing right at the stage edge can raise rear_high to 20000-35000 while rear_low still
    // sees the 60 mm stage fascia (45000-56000, diff >= 14000). A 300 mm outer wall has diff < 2000.
    // Includes full single-channel failover if adc/rear or adc/rear_low is damaged in combat!
    bool rear_climb_lip() const {
        if (rear_lip()) return true;
        const int lo = raw(rear_low);
        const int hi = raw(rear_high);
        if (front_wall() && lo >= 26000 && hi > 0 && (lo - hi) >= 14000) return true;
        if (hi == 0 && front_wall() && lo >= 22000) return true;
        if (lo == 0 && front_wall() && std::min(fl(), fr()) >= 20000 && hi > 0 && hi <= 13500) return true;
        return false;
    }
    bool left_lip() const { return face_lip(2); }
    bool right_lip() const { return face_lip(3); }
    bool any_lip() const { return front_lip() || rear_lip() || left_lip() || right_lip(); }

    bool front_wall() const { return face_wall(0) || std::min(fl(), fr()) >= 25000; }
    bool rear_wall() const { return face_wall(1); }
    bool left_wall() const { return face_wall(2); }
    bool right_wall() const { return face_wall(3); }

    // Relative heading to the strongest visible stage lip (0=front, 180=rear, +90=left, -90=right).
    std::optional<double> lip_heading() const {
        static constexpr std::array<double, 4> angles{0., 180., 90., -90.};
        std::optional<double> best;
        int best_diff = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            if (!face_lip(i)) continue;
            const int diff = ch[2 * i].value - face_high(i);
            if (!best || diff > best_diff) {
                best = angles[i];
                best_diff = diff;
            }
        }
        if (!best && rear_climb_lip()) return 180.;
        return best;
    }

    // True ONLY when truly in the 70 cm outer floor lane — NEVER on a 150 mm energy block on stage!
    // Includes dead-zone robustness both when nose is jammed < 8 cm into an outer wall AND when
    // nose/tail is jammed < 8 cm into the 60 mm stage lip (low ADC dips to 11000-21500 while high
    // ADC sees open air <= 11500 and the opposite face confirms the 300 mm outer arena wall).
    bool floor_signature() const {
        const bool fl_w = front_lip() && raw(rear_high) >= 16500;
        const bool rl_w = rear_lip() && (raw(front_high) >= 16500 ||
            (raw(front_high) >= 12000 && std::max(left(), right()) >= 21000));
        const bool ll_w = left_lip() && right_h() >= 16500;
        const bool rsl_w = right_lip() && left_h() >= 16500;
        const bool front_dz_lip = raw(front_low) >= 11000 && raw(front_high) > 0 &&
            raw(front_high) <= 11500 && (raw(front_low) - raw(front_high)) >= 2800 &&
            rear_wall();
        const bool rear_dz_lip = raw(rear_low) >= 11000 && raw(rear_high) > 0 &&
            raw(rear_high) <= 11500 && (raw(rear_low) - raw(rear_high)) >= 2800 &&
            front_wall();
        const bool rear_failover_floor = (raw(rear_high) == 0 && front_wall() &&
            std::min(fl(), fr()) >= 18000 && raw(rear_low) >= 22000);
        if (fl_w || rl_w || ll_w || rsl_w || front_dz_lip || rear_dz_lip || rear_failover_floor) return true;
        // Only 90-degree adjacent wall pairs occur in an outer arena corner — NEVER front+rear
        // (which can occur on stage when sandwiched between a robot and a block!).
        // If front_low is offline/damaged, require both front diagonals to corroborate the wall.
        const bool fw_corner = (raw(front_low) > 0)
            ? front_wall()
            : (raw(front_high) >= 24000 && std::min(fl(), fr()) >= 21000);
        if (fw_corner && (left_wall() || right_wall())) return true;
        return rear_wall() && (left_wall() || right_wall());
    }
};

struct EncoderState {
    bool valid = false;
    double left_rpm = 0.;
    double right_rpm = 0.;
    double avg_rpm() const { return 0.5 * (left_rpm + right_rpm); }
    double diff_rpm() const { return right_rpm - left_rpm; }
};

bool should_brake_reverse(const EncoderState& enc, int elapsed_ms) {
    return elapsed_ms < 140 && (enc.valid ? enc.avg_rpm() < -35. : elapsed_ms < 70);
}

EncoderState read_encoders(const arena::Observation& obs) {
    const auto* rl = obs.latest("encoder/rear_left");
    const auto* rr = obs.latest("encoder/rear_right");
    const bool ok_l = rl && !rl->values.empty() && obs.now_ms - rl->at_ms <= 60;
    const bool ok_r = rr && !rr->values.empty() && obs.now_ms - rr->at_ms <= 60;
    if (!ok_l || !ok_r) return {};
    return {true, static_cast<double>(rl->values[0]), static_cast<double>(rr->values[0])};
}

struct VisibleBlocks {
    std::optional<double> own_offset;
    std::optional<double> scoring_offset;
    std::optional<double> neutral_offset;
    int frame_ms = -1;
};

VisibleBlocks read_blocks(const arena::Observation& obs, int own_id) {
    const auto* image = obs.latest("tag/body");
    // Luckfox camera streams at 15 fps (~66.7 ms/frame): keep frames fresh up to 120 ms.
    if (!image || obs.now_ms - image->at_ms > 120) return {};
    VisibleBlocks result;
    result.frame_ms = image->at_ms;
    int own_height = 0;
    int scoring_height = 0;
    int scoring_priority = 0;
    double neutral_sum = 0.;
    int neutral_weight = 0;
    for (const auto& tag : arena::april_tags(image)) {
        double x = 0.;
        int top = tag.corners.front()[1];
        int bottom = top;
        for (const auto& corner : tag.corners) {
            x += corner[0] * .25;
            top = std::min(top, corner[1]);
            bottom = std::max(bottom, corner[1]);
        }
        const double offset = x - 159.5;
        const int height = bottom - top;
        if (tag.id == 0) {
            // Blend adjacent faces so the aim point stays stable as their apparent sizes change.
            const auto horizontal = std::minmax_element(tag.corners.begin(), tag.corners.end(),
                [](const auto& a, const auto& b) { return a[0] < b[0]; });
            const int weight = height * ((*horizontal.second)[0] - (*horizontal.first)[0]);
            neutral_sum += offset * weight;
            neutral_weight += weight;
        }
        if (tag.id == own_id) {
            // A block needs to intersect the shovel's projected path to interrupt the run.
            if (height >= 24 && height > own_height && std::abs(offset) <= 1.35 * height + 8.) {
                result.own_offset = offset;
                own_height = height;
            }
        } else {
            const int priority = (tag.id == 0) ? 1 : (tag.id == 3 - own_id ? 3 : 0);
            if (priority == 0 || height < 18 || std::abs(offset) > 115.) continue;
            if (priority > scoring_priority || (priority == scoring_priority && height > scoring_height)) {
                result.scoring_offset = offset;
                scoring_priority = priority;
                scoring_height = height;
            }
        }
    }
    if (neutral_weight > 0) result.neutral_offset = neutral_sum / neutral_weight;
    return result;
}

class LowProfileBot {
    enum class Mode { launch, deck, recover };
    enum class LaunchStep { climb, brake, turn_center, chase_neutral };
    enum class DeckStep { hunt, patrol_turn, retreat, edge_turn, rear_save, unstick, avoid_back, avoid_block };
    enum class RecStep {
        scan, align_turn, square_up, corner_turn, corner_drive,
        run_up, climb, roll_in, brake, turn_center, unload, lane_shift, dismount
    };

    InfraredRing ir;

    Mode mode = Mode::launch;
    LaunchStep launch_step = LaunchStep::climb;
    DeckStep deck_step = DeckStep::hunt;
    RecStep rec_step = RecStep::scan;

    int step_since = 0;
    int last_now_ms = -1;
    int step_dt_ms = 10;
    double overload = 0.;
    int floor_ms = 0;
    int all_lost_ms = 0;
    int jam_ms = 0;
    int rim_straddle_ms = 0;
    int rim_seen_until = -1;
    int scan_stuck_ms = 0;
    int rear_tailgate_ms = 0;
    int capsized_since = -1;
    int level_since = -1;
    int aligned_since = -1;
    int rear_lost_since = -1;
    int own_tag_id = 1;
    bool saw_pitch = false;
    std::optional<double> boot_yaw;
    std::optional<double> square_yaw;
    double climb_yaw = 0.;

    // Smooth fixed-PWM turn tracking (eliminates stutter & left-right oscillation).
    double turn_target = 0.;
    int turn_dir = 1;
    int turn_lock_until = -1;
    int last_edge_turn = 1;
    int edge_bounce_count = 0;
    bool opening_patrol = false;

    // Own-block avoidance & post-retreat cliff guard.
    static constexpr int avoid_reverse_ms = 220;
    static constexpr int avoid_brake_ms = 120;
    static constexpr int avoid_turn_ms = 380;
    static constexpr int avoid_turn_pwm = 36;
    int avoid_dir = 1;
    int avoid_ignore_dir = 0;
    int avoid_ignore_until = -1;
    double avoided_block_yaw = 0.;
    double last_cliff_yaw = 0.;
    int cliff_guard_until = -1;
    int outer_wall_seen_until = -1;
    double last_scoring_bearing = 0.;
    int scoring_seen_until = -1;

    // Last deck command for wall-jam / stall detection.
    int last_spd_cmd = 0;
    int last_turn_cmd = 0;

    double launch_neutral_yaw = 0.;
    int launch_neutral_frame = -1;

    // Frontal tracking persists briefly through a weak but consistent return.
    int front_track_until = -1;
    int push_hold_until = -1;

    // Recovery stuck-climb counter, corner-shift tracking & scan tracking.
    int climb_fails = 0;
    int corner_shifts = 0;
    int corner_shift_dir = 1;
    double corner_drive_yaw = 0.;
    int scan_dir = 1;
    double scan_swept = 0.;
    double prev_yaw = 0.;
    bool has_prev_yaw = false;

    void reset_state(int now_ms) {
        mode = Mode::launch;
        launch_step = LaunchStep::climb;
        deck_step = DeckStep::hunt;
        rec_step = RecStep::scan;
        step_since = now_ms;
        overload = 0.;
        floor_ms = 0;
        all_lost_ms = 0;
        jam_ms = 0;
        rim_straddle_ms = 0;
        rim_seen_until = -1;
        scan_stuck_ms = 0;
        rear_tailgate_ms = 0;
        capsized_since = -1;
        level_since = -1;
        aligned_since = -1;
        rear_lost_since = -1;
        saw_pitch = false;
        turn_dir = 1;
        turn_lock_until = -1;
        edge_bounce_count = 0;
        opening_patrol = false;
        avoid_dir = 1;
        avoid_ignore_dir = 0;
        avoid_ignore_until = -1;
        cliff_guard_until = -1;
        outer_wall_seen_until = -1;
        scoring_seen_until = -1;
        last_spd_cmd = 0;
        last_turn_cmd = 0;
        launch_neutral_frame = -1;
        front_track_until = -1;
        push_hold_until = -1;
        climb_fails = 0;
        corner_shifts = 0;
        corner_shift_dir = 1;
        scan_dir = 1;
        scan_swept = 0.;
        has_prev_yaw = false;
        boot_yaw.reset();
        square_yaw.reset();
    }

    void enter_deck(int now_ms) {
        opening_patrol = mode == Mode::launch;
        mode = Mode::deck;
        deck_step = DeckStep::hunt;
        step_since = now_ms;
        floor_ms = 0;
        all_lost_ms = 0;
        jam_ms = 0;
        rim_straddle_ms = 0;
        rim_seen_until = -1;
        scan_stuck_ms = 0;
        rear_tailgate_ms = 0;
        level_since = -1;
        saw_pitch = false;
        climb_fails = 0;
        corner_shifts = 0;
        front_track_until = -1;
        push_hold_until = -1;
        avoid_ignore_until = -1;
        cliff_guard_until = -1;
        outer_wall_seen_until = -1;
        scoring_seen_until = -1;
    }

    void enter_recover(int now_ms) {
        mode = Mode::recover;
        rec_step = RecStep::scan;
        step_since = now_ms;
        floor_ms = 0;
        all_lost_ms = 0;
        jam_ms = 0;
        rim_straddle_ms = 0;
        scan_stuck_ms = 0;
        rear_tailgate_ms = 0;
        level_since = -1;
        aligned_since = -1;
        rear_lost_since = -1;
        saw_pitch = false;
        climb_fails = 0;
        corner_shifts = 0;
        avoid_ignore_until = -1;
        cliff_guard_until = -1;
        scoring_seen_until = -1;
        scan_swept = 0.;
        scan_dir = (ir.left() > ir.right()) ? 1 : -1;
    }

    // The front-side probes can both see the wall ahead. The rear-side probe
    // must corroborate its own side before we move along the lane.
    int corner_escape_dir(bool front_probe_missing, int threshold = 14500) const {
        if (corner_shifts >= 3) return 0;
        // When the rear can see the stage lip near this cardinal, the outer
        // side wall is beyond the close-return band of the rear quarter.
        const int closest_wall = front_probe_missing && ir.rear_lip() ? 24500 : 65535;
        const auto side_wall = [threshold, closest_wall](int front, int rear) {
            // A much stronger rear-side return can be an opponent on the stage.
            if (front < threshold || rear < threshold || rear > closest_wall || rear > front + 7500) return 0;
            return rear;
        };
        const int left = side_wall(ir.left_h_front(), ir.left_h_rear());
        const int right = side_wall(ir.right_h_front(), ir.right_h_rear());
        if (front_probe_missing && left > 0 && right > 0 && std::abs(left - right) < 5500) {
            const int front_difference = ir.right_h_front() - ir.left_h_front();
            if (std::abs(front_difference) >= 1500) return front_difference > 0 ? 1 : -1;
        }
        if (right > left + 1800) return 1;
        if (left > right + 1800) return -1;
        return 0;
    }

    arena::Action start_corner_shift(int dir, const Attitude& att, int now_ms) {
        ++corner_shifts;
        corner_shift_dir = (dir >= 0) ? 1 : -1;
        // Snap drive heading to the exact 90-deg cardinal floor-lane axis relative to boot_yaw
        // so corner shifts NEVER run diagonally into a 60 mm stage corner!
        const double base_yaw = boot_yaw
            ? (*boot_yaw + 90. * std::round(std::remainder(att.yaw - *boot_yaw, 360.) / 90.))
            : att.yaw;
        corner_drive_yaw = std::remainder(base_yaw + corner_shift_dir * 90., 360.);
        rec_step = RecStep::corner_turn;
        start_turn(corner_drive_yaw, corner_shift_dir, now_ms);
        return emit(0, corner_shift_dir * 38);
    }

    arena::Action emit(int speed, int turn = 0) {
        last_spd_cmd = speed;
        last_turn_cmd = turn;
        return drive(speed, turn);
    }

    arena::Action emit_hunt(int speed, int turn = 0) {
        deck_step = DeckStep::hunt;
        opening_patrol = false;
        return emit(speed, turn);
    }

    bool floor_lane_confirmed(const EdgeInputs& edges, bool recently_at_rim = false) const {
        return ir.floor_signature() && (!edges.both_front_offline() || recently_at_rim || ir.any_lip());
    }

    void start_turn(double target_yaw, int dir, int now_ms) {
        turn_target = std::remainder(target_yaw, 360.);
        turn_dir = dir >= 0 ? 1 : -1;
        step_since = now_ms;
    }

    bool turn_done(const Attitude& att, double tol_deg = 12.) const {
        const double err = heading_error(turn_target, att.yaw);
        const double projected = err - 0.07 * att.yaw_rate;
        return std::abs(err) <= tol_deg || (projected * turn_dir <= 0. && std::abs(err) < 35.);
    }

    void begin_square(int now_ms) {
        rec_step = RecStep::square_up;
        step_since = now_ms;
        aligned_since = -1;
        square_yaw.reset();
    }

    double square_error(const Attitude& att) {
        // Hold the chosen axis through this attempt, even if a collision carries
        // the chassis momentarily across the 45° boundary between two axes.
        if (!square_yaw) {
            const double relative = std::remainder(att.yaw - *boot_yaw, 360.);
            square_yaw = *boot_yaw + 90. * std::round(relative / 90.);
            aligned_since = -1;
        }
        return heading_error(*square_yaw, att.yaw);
    }

    static bool aligned(double error, double yaw_rate) {
        return std::abs(error) <= 4. && std::abs(yaw_rate) <= 12.;
    }

    static int square_trim(double error, double yaw_rate) {
        const double projected = error - .045 * std::clamp(yaw_rate, -400., 400.);
        if (std::abs(error) <= 4. || error * projected <= 0.) return 0;
        const int pwm = std::abs(projected) > 18. ? 34 : 13;
        return error > 0. ? pwm : -pwm;
    }

    int climb_trim(const Attitude& att, bool grounded) const {
        // Never apply differential wheel trim while pitched, rolled, or airborne over the
        // 60 mm stage lip: asymmetric wheel torque breaks traction and causes yaw runaway!
        if (!grounded || std::abs(att.pitch) >= 5.5 || std::abs(att.roll) >= 5.0) return 0;
        const double error = heading_error(climb_yaw, att.yaw);
        return std::clamp(static_cast<int>(std::lround(.45 * error - .10 * att.yaw_rate)), -4, 4);
    }

    double next_bounce_deg() {
        return (++edge_bounce_count % 2 == 0) ? 136. : 120.;
    }

    // -------------------------------------------------------------------------
    // 1. LAUNCH: reverse up the stage lip, then look for and approach the neutral block.
    // -------------------------------------------------------------------------
    arena::Action step_launch(const arena::Observation& obs, const Attitude& att,
                              const EdgeInputs& edges, const EncoderState& enc) {
        const int now_ms = obs.now_ms;
        if (launch_step == LaunchStep::climb) {
            if (std::abs(att.pitch) >= 6.0) saw_pitch = true;
            const bool flat = std::abs(att.pitch) < 5.5 && std::abs(att.roll) < 7.0;
            const bool rear_only_landing = edges.both_front_offline() && edges.rear_supported() &&
                now_ms - step_since >= 500 && !ir.floor_signature() && !ir.any_lip() && ir.front_h() < 20000;
            if (saw_pitch && flat && (edges.supported() || rear_only_landing)) {
                if (level_since < 0) level_since = now_ms;
                if (now_ms - level_since >= 45) {
                    launch_step = LaunchStep::brake;
                    step_since = now_ms;
                    return emit(should_brake_reverse(enc, 0) ? 22 : 0, 0);
                }
            } else {
                level_since = -1;
            }
            if (now_ms - step_since >= 2500) {
                enter_recover(now_ms);
                return emit(0, 0);
            }
            const int pwm = level_since >= 0 ? govern_reverse(115, 24, enc.valid, enc.avg_rpm())
                                            : ((now_ms - step_since > 1600) ? -48 : -44);
            return emit(pwm, climb_trim(att, edges.supported()));
        }

        if (launch_step == LaunchStep::brake) {
            // Stop the reverse drift before turning across the nearby side of the stage.
            if (should_brake_reverse(enc, now_ms - step_since)) return emit(22, 0);
            launch_step = LaunchStep::turn_center;
            start_turn(*boot_yaw + 145., 1, now_ms);
            return emit(0, 38);
        }

        if (floor_lane_confirmed(edges) && std::abs(att.pitch) < 8. && std::abs(att.roll) < 9.) {
            enter_recover(now_ms);
            return emit(0, 0);
        }
        const int elapsed = now_ms - step_since;
        const VisibleBlocks blocks = read_blocks(obs, own_tag_id);
        const bool chasing = launch_step == LaunchStep::chase_neutral;
        if ((edges.front_lost() && (chasing || elapsed >= 180)) || blocks.own_offset) {
            enter_deck(now_ms);
            return step_deck(obs, att, edges, enc);
        }
        if (!edges.front_lost() && blocks.neutral_offset && blocks.frame_ms > launch_neutral_frame) {
            const double capture_yaw = att.yaw - .001 * (now_ms - blocks.frame_ms) * att.yaw_rate;
            launch_neutral_yaw = capture_yaw + std::atan2(-*blocks.neutral_offset, 154.62) * 180. / pi;
            launch_neutral_frame = blocks.frame_ms;
            if (launch_step == LaunchStep::turn_center) {
                launch_step = LaunchStep::chase_neutral;
                step_since = now_ms;
            }
        }
        if (launch_step == LaunchStep::chase_neutral) {
            if (now_ms - step_since >= 1350 || now_ms - launch_neutral_frame > 250) {
                enter_deck(now_ms);
                return step_deck(obs, att, edges, enc);
            }
            const double error = heading_error(launch_neutral_yaw, att.yaw);
            const int turn = static_cast<int>(std::lround(std::clamp(.95 * error - .08 * att.yaw_rate, -35., 35.)));
            const int reduction = static_cast<int>(std::lround(.90 * std::abs(error) + .06 * std::abs(att.yaw_rate)));
            return emit(std::max(0, 52 - reduction), turn);
        }
        if (turn_done(att, 9.) || elapsed >= 950) {
            enter_deck(now_ms);
            return step_deck(obs, att, edges, enc);
        }
        return emit(0, 38);
    }

    // -------------------------------------------------------------------------
    // 2. DECK: instant -100% edge brake + encoder-governed high-torque combat
    //          + straight chord patrol + wall-jam unstick.
    // -------------------------------------------------------------------------
    arena::Action step_deck(const arena::Observation& obs, const Attitude& att,
                             const EdgeInputs& edges, const EncoderState& enc) {
        const int now_ms = obs.now_ms;
        const int fl = ir.fl();
        const int fr = ir.fr();
        const bool diagonal_pair = fl > 0 && fr > 0;
        const bool side_overhang = ir.sees_deck_edge_to_side();
        const int decay_ms = std::max(1, (step_dt_ms * 5) / 4);
        const bool all_lost = edges.both_front_lost() && edges.both_rear_lost();
        all_lost_ms = all_lost ? (all_lost_ms + step_dt_ms) : std::max(0, all_lost_ms - decay_ms);
        // Track rim-straddle across ALL deck sub-steps (never reset by retreat <-> edge_turn!),
        // so straddling sideways along the stage edge immediately dismounts into clean recovery!
        const bool rim_straddle =
            (std::abs(att.roll) >= 11.5 || std::abs(att.pitch) >= 13.5) &&
            (edges.front_lost() || edges.rear_lost());
        rim_straddle_ms = rim_straddle
            ? (rim_straddle_ms + step_dt_ms)
            : std::max(0, rim_straddle_ms - decay_ms);
        if (rim_straddle_ms >= 90) rim_seen_until = now_ms + 900;
        // With both front switches offline, a robot and a block can look like
        // adjacent outer walls. Confirm the stage lip or a recent rim crossing.
        const bool floor_hint = std::abs(att.pitch) < 8. && std::abs(att.roll) < 9. &&
            floor_lane_confirmed(edges, now_ms < rim_seen_until);
        floor_ms = floor_hint ? (floor_ms + step_dt_ms) : std::max(0, floor_ms - decay_ms);
        if (rim_straddle_ms >= 480) {
            enter_recover(now_ms);
            rec_step = RecStep::dismount;
            const int down_dir = (att.roll < 0.) ? 1 : -1;
            return emit(38, std::abs(att.roll) >= 9.0 ? down_dir * 34 : 0);
        }
        if (floor_ms >= 260 || all_lost_ms >= 460) {
            enter_recover(now_ms);
            return emit(0, 0);
        }

        // --- Active edge-avoidance & unstick maneuvers ---
        if (deck_step == DeckStep::retreat) {
            const int elapsed = now_ms - step_since;
            if (elapsed >= 600) {
                enter_recover(now_ms);
                return emit(0, 0);
            }
            // Once the front is supported, bring the rear back before turning.
            if (elapsed >= 60 && !edges.front_lost() && edges.rear_lost()) {
                deck_step = DeckStep::rear_save;
                step_since = now_ms;
                return emit(govern_forward(145, 34, enc.valid, enc.avg_rpm()), 0);
            }
            const bool rear_near_wall = (ir.rear_h() >= 14500);
            if (!edges.front_lost() && (elapsed >= 245 || (elapsed >= 165 && rear_near_wall))) {
                deck_step = DeckStep::edge_turn;
                start_turn(att.yaw + last_edge_turn * next_bounce_deg(), last_edge_turn, now_ms);
                return emit(0, turn_dir * 40);
            }
            if (edges.front_lost()) {
                // Arrest the outward motion first, then cap the retreat itself.
                // A rear or side overhang calls for earlier reverse braking.
                const bool backing = enc.valid ? enc.avg_rpm() < -60. : elapsed >= 110;
                if (!backing) return emit(-100, 0);
                const int limit = edges.rear_lost() || side_overhang ? 115 : 175;
                return emit(govern_reverse(limit, 68, enc.valid, enc.avg_rpm()), 0);
            }
            // Phase 2: All front wheels back on stage -> velocity-capped pull-back (~16-18 cm)
            // so we clear the cliff before pivoting without rocketing backward off the far cliff!
            return emit(govern_reverse(185, 42, enc.valid, enc.avg_rpm()), 0);
        }

        if (deck_step == DeckStep::edge_turn) {
            const int elapsed = now_ms - step_since;
            if (edges.front_lost() && elapsed >= 20) {
                deck_step = DeckStep::retreat;
                step_since = now_ms;
                last_cliff_yaw = att.yaw;
                cliff_guard_until = now_ms + 1100;
                return emit(-100, 0);
            }
            // If a rear wheel starts swinging over the cliff during an edge pivot and the front
            // is open toward stage interior, pull slightly forward instead of spinning the tail off!
            if (elapsed >= 20 && !edges.front_lost() && edges.rear_lost() &&
                std::abs(att.pitch) < 5.5 && std::abs(att.roll) < 6.5 && ir.front_h() < 14500) {
                deck_step = DeckStep::rear_save;
                step_since = now_ms;
                return emit(govern_forward(190, 40, enc.valid, enc.avg_rpm()), 0);
            }
            if (turn_done(att, 14.) || elapsed >= 880) {
                deck_step = DeckStep::hunt;
                step_since = now_ms;
                return emit(22, 0);
            }
            // Only early-exit onto a confirmed tall robot away from the outer wall/corner!
            const bool clean_robot_ahead = diagonal_pair && ir.front_h() >= 25000 &&
                std::min(fl, fr) < 12000 && std::max(fl, fr) < 16500;
            if (elapsed >= 340 && !edges.front_lost() && clean_robot_ahead) {
                deck_step = DeckStep::hunt;
                step_since = now_ms;
                return emit(26, 0);
            }
            return emit(0, turn_dir * 40);
        }

        if (deck_step == DeckStep::rear_save) {
            if (edges.front_lost()) {
                deck_step = DeckStep::retreat;
                step_since = now_ms;
                last_cliff_yaw = att.yaw;
                cliff_guard_until = now_ms + 1100;
                return emit(-100, 0);
            }
            const int elapsed = now_ms - step_since;
            const bool front_wall_near = ir.front_h() >= 13500 || std::max(ir.fl(), ir.fr()) >= 15500;
            if (front_wall_near && !edges.rear_lost() && elapsed >= 60) {
                last_edge_turn = diagonal_pair ? (fl >= fr ? -1 : 1) : (ir.right() >= ir.left() ? 1 : -1);
                deck_step = DeckStep::edge_turn;
                start_turn(att.yaw + last_edge_turn * 115., last_edge_turn, now_ms);
                return emit(0, turn_dir * 42);
            }
            if ((elapsed >= 160 && !edges.rear_lost()) || elapsed >= 380) {
                deck_step = DeckStep::hunt;
                step_since = now_ms;
            } else {
                // If an opponent is pushing our rear, curve laterally off their wedge instead of
                // driving straight across the stage toward the far cliff!
                const int juke = edges.rear_supported() && ir.rear() >= 18000
                    ? (ir.right() >= ir.left() ? 30 : -30) : 0;
                return emit(govern_forward(205, 44, enc.valid, enc.avg_rpm()), juke);
            }
        }

        if (deck_step == DeckStep::unstick) {
            // Pull back ~20 cm out of an outer-wall corner dead-zone so ADCs read cleanly again.
            const int elapsed = now_ms - step_since;
            if (floor_ms >= 100) {
                enter_recover(now_ms);
                return emit(0, 0);
            }
            if ((elapsed >= 80 && edges.rear_lost() && std::abs(att.pitch) < 5. && std::abs(att.roll) < 6.) ||
                elapsed >= 340) {
                if (ir.floor_signature()) {
                    enter_recover(now_ms);
                    return emit(0, 0);
                }
                last_edge_turn = (ir.right() >= ir.left()) ? 1 : -1;
                deck_step = DeckStep::edge_turn;
                start_turn(att.yaw + last_edge_turn * 135., last_edge_turn, now_ms);
                return emit(0, turn_dir * 40);
            }
            return emit(govern_reverse(180, 42, enc.valid, enc.avg_rpm()), 0);
        }

        // --- Wall-jam / corner dead-zone guard (encoders + IMU) ---
        // Require ir.front() < 24000 so this ONLY triggers when jammed nose-first inside the
        // < 8 cm Sharp IR dead-zone against an outer arena wall, NEVER during a close robot duel!
        const bool wall_deadzone_jam =
            ir.front() < 24000 && std::abs(att.yaw_rate) < 8.0 &&
            ((std::abs(last_turn_cmd) >= 16 || (enc.valid && std::abs(enc.diff_rpm()) >= 140.)) ||
             (enc.valid && last_spd_cmd >= 15 && std::abs(enc.avg_rpm()) < 30.));
        if (wall_deadzone_jam) {
            jam_ms += step_dt_ms;
            if (jam_ms >= 850) {
                jam_ms = 0;
                deck_step = DeckStep::unstick;
                step_since = now_ms;
                return emit(-42, 0);
            }
        } else {
            jam_ms = std::max(0, jam_ms - 2 * step_dt_ms);
        }

        // --- Edge trigger checks (Priority 1) ---
        if (edges.front_lost()) {
            if (edges.front_left == 0 && edges.front_right != 0) last_edge_turn = -1;
            else if (edges.front_right == 0 && edges.front_left != 0) last_edge_turn = 1;
            else last_edge_turn = -last_edge_turn;
            deck_step = DeckStep::retreat;
            step_since = now_ms;
            last_cliff_yaw = att.yaw;
            cliff_guard_until = now_ms + 1100;
            front_track_until = -1;
            push_hold_until = -1;
            rear_lost_since = -1;
            return emit(-100, 0);
        }
        // A side overhang corroborates a single unsupported rear corner.
        const bool front_edge_close = (std::max({ir.fl(), ir.fr(), ir.front_h()}) >= 15000);
        if (!front_edge_close && (edges.both_rear_lost() || (side_overhang && edges.rear_lost())) &&
            std::abs(att.pitch) < 4.0 && std::abs(att.roll) < 5.0) {
            if (rear_lost_since < 0) rear_lost_since = now_ms;
            if (now_ms - rear_lost_since >= 40) {
                deck_step = DeckStep::rear_save;
                step_since = now_ms;
                rear_lost_since = -1;
                return emit(govern_forward(205, 44, enc.valid, enc.avg_rpm()), 0);
            }
        } else {
            rear_lost_since = -1;
        }

        if (deck_step == DeckStep::avoid_back) {
            const int elapsed = now_ms - step_since;
            if (edges.rear_supported() && ir.rear_h() < 15500 && elapsed < avoid_reverse_ms) {
                return emit(govern_reverse(150, 68, enc.valid, enc.avg_rpm()), 0);
            }
            deck_step = DeckStep::avoid_block;
            step_since = now_ms;
        }

        if (deck_step == DeckStep::avoid_block) {
            const int elapsed = now_ms - step_since;
            // Brake before and after the fixed, calibrated half-turn.
            if (elapsed < avoid_brake_ms) return emit(0, 0);
            if (elapsed < avoid_brake_ms + avoid_turn_ms) return emit(0, avoid_dir * avoid_turn_pwm);
            if (elapsed < 2 * avoid_brake_ms + avoid_turn_ms) return emit(0, 0);
            avoid_ignore_dir = -avoid_dir;
            avoid_ignore_until = now_ms + 750;
            deck_step = DeckStep::hunt;
            step_since = now_ms;
        }

        const bool clear_to_steer = !floor_hint && edges.supported() &&
            std::abs(att.pitch) < 6. && std::abs(att.roll) < 7.;
        const VisibleBlocks blocks = clear_to_steer ? read_blocks(obs, own_tag_id) : VisibleBlocks{};
        if (blocks.own_offset) {
            if (now_ms < avoid_ignore_until) return emit(0, 0);
            // Pixel X increases to the camera's right and positive yaw turns left.
            const double offset = *blocks.own_offset;
            const int dir = std::abs(offset) > 5. ? (offset > 0. ? 1 : -1)
                                                 : (ir.right_h() >= ir.left_h() ? 1 : -1);
            avoid_dir = dir;
            avoided_block_yaw = att.yaw + std::atan2(-offset, 154.6) * 180. / pi;
            front_track_until = -1;
            push_hold_until = -1;
            turn_lock_until = -1;
            scoring_seen_until = -1;
            opening_patrol = false;
            step_since = now_ms;
            if (edges.rear_supported() && ir.rear_h() < 15500) {
                deck_step = DeckStep::avoid_back;
                return emit(govern_reverse(150, 68, enc.valid, enc.avg_rpm()), 0);
            }
            deck_step = DeckStep::avoid_block;
            return emit(0, 0);
        }
        const double avoided_bearing = heading_error(avoided_block_yaw, att.yaw);
        if (now_ms < avoid_ignore_until && std::abs(avoided_bearing) <= 55.) {
            // A wall-triggered turn can quickly bring the same block back into the ADC beam.
            return emit_hunt(0, avoided_bearing < 0. ? 34 : -34);
        }
        if (blocks.scoring_offset) {
            last_scoring_bearing = std::atan2(-*blocks.scoring_offset, 154.6) * 180. / pi;
            scoring_seen_until = now_ms + 180;
        }

        // --- Target tracking & velocity-capped high-torque push (Priority 2) ---
        const int f = ir.front();
        const int sl = ir.left();
        const int sr = ir.right();
        const int rr = now_ms < avoid_ignore_until ? 7944 : ir.rear();
        const int fh = ir.front_h();
        const int low = ir.front_l();
        const int live_diagonal = std::max(fl, fr);

        // A missing diagonal is zero; a live probe seeing open air stays near 7944.
        // With a missing probe, a similar return across both frontal heights corroborates
        // the remaining diagonal. With no diagonals, require a closer frontal return.
        const bool wall_without_pair = !diagonal_pair &&
            std::min(fh, low) >= (live_diagonal > 0 ? 14400 : 15800) &&
            std::abs(fh - low) <= 2200 &&
            (live_diagonal == 0 || (live_diagonal >= 10200 && live_diagonal <= f + 2500));
        const bool wide_outer_wall = wall_without_pair || (fh >= 14400 && std::min(fl, fr) >= 10200);
        const auto advance = [&](int pwm) {
            return diagonal_pair && !edges.both_front_offline()
                ? pwm : govern_forward(175, pwm, enc.valid, enc.avg_rpm());
        };

        // Outer arena wall caution (recalibrated for recessed adc/front at x=109.8 mm):
        // - near_outer_wall: BOTH front diagonals >= 11500 (stays ON all the way to the cliff!)
        // - angled_outer_wall: one diagonal in wall band [14200..22500] OR corroborated by opposite
        //   diagonal >= 10000 — so a close opponent beside our nose (fl=27500, fr=7944) mid-stage
        //   NEVER falsely throttles our pursuit into a stalemate circle!
        const bool paired_wall = std::min(fl, fr) >= 10600 && std::max(fl, fr) <= 25000;
        if (paired_wall) outer_wall_seen_until = now_ms + 240;
        const bool near_outer_wall = (std::min(fl, fr) >= 11500) || wall_without_pair ||
                                     side_overhang || now_ms < outer_wall_seen_until;
        const bool angled_outer_wall =
            (fl >= 14200 && fl <= 22500) || (fr >= 14200 && fr <= 22500) ||
            (std::max(fl, fr) >= 14200 && std::min(fl, fr) >= 10000);
        const int approach_rpm = near_outer_wall ? 195 : 220;
        if ((near_outer_wall || angled_outer_wall) && enc.valid && enc.avg_rpm() > approach_rpm) {
            turn_lock_until = -1;
            return emit_hunt(-24);
        }
        const bool fast_turn = clear_to_steer && diagonal_pair && !near_outer_wall &&
            now_ms >= cliff_guard_until && edges.front_left > 0 && edges.front_right > 0 &&
            edges.rear_supported();

        // Low-only obstacle check (150 mm blocks hit both channels; this catches low lips/debris).
        const bool looks_like_low_obj = (ir.front_l() >= 19500 && ir.front_h() > 0 && ir.front_h() < 15500);
        const int diff = diagonal_pair ? fl - fr : 0;
        const bool acquire_front = f >= 18500;
        const bool can_hold_front = clear_to_steer && diagonal_pair && !wide_outer_wall && !looks_like_low_obj;
        const bool keep_front = can_hold_front && now_ms < front_track_until &&
            (f >= 17500 || (fh >= 14500 && live_diagonal >= 15000 && std::abs(diff) >= 3600));
        if (can_hold_front && (acquire_front || (keep_front && f >= 17500)))
            front_track_until = now_ms + 150;

        // Brief close-contact hold (40 ms) through <10 cm saturation dip so we release
        // immediately when the opponent drops over the cliff and NEVER follow them off!
        if (!looks_like_low_obj && f >= 32000) push_hold_until = now_ms + 40;

        // IMU anti-wheelie stabilizer (SDK pitch < 0 means nose UP!):
        const double nose_up = -att.pitch;

        // Direct front lock: high-torque push mid-stage, tight encoder-governed cap near the cliff!
        if (acquire_front || keep_front || now_ms < push_hold_until) {
            const bool close_robot = !looks_like_low_obj && (f >= 30000 || now_ms < push_hold_until);
            int trim = 0;
            if (close_robot) {
                if (std::abs(diff) >= 3200) trim = std::clamp(diff / 1800, -8, 8);
            } else if (std::abs(diff) >= 3600) {
                // Balanced lead steering during mid-stage pursuit breaks circling stalemates
                // without pulling off-center in cliff-edge exchanges.
                trim = std::clamp(diff / 1500, -11, 11);
            }
            if (fast_turn) {
                // Brake the angular momentum left over from the acquisition turn.
                const int damping = static_cast<int>(std::lround(.055 * att.yaw_rate));
                const int limit = close_robot ? 8 : 14;
                trim = std::clamp(trim - damping, -limit, limit);
            }
            int spd = 29;
            if (looks_like_low_obj) {
                spd = near_outer_wall ? 16 : 20;
            } else if (close_robot) {
                if (near_outer_wall) {
                    // Use extra torque only while the wheels are moving slowly.
                    spd = (enc.valid && enc.avg_rpm() > 215.)
                        ? 0
                        : govern_forward(175, 52, enc.valid, enc.avg_rpm());
                } else if (angled_outer_wall) {
                    spd = govern_forward(195, 58, enc.valid, enc.avg_rpm());
                } else {
                    // Open mid-stage: stronger contact push, still governed by
                    // wheel speed and the direct battery's current protection.
                    const bool oblique_contact = diagonal_pair && std::min(fl, fr) < 12000 &&
                        std::abs(diff) >= 16000;
                    spd = govern_forward(oblique_contact ? 255 : 350, 70, enc.valid, enc.avg_rpm());
                }
            } else {
                spd = near_outer_wall ? govern_forward(175, 20, enc.valid, enc.avg_rpm())
                                      : (angled_outer_wall ? 27 : 35);
            }
            if (!acquire_front && !close_robot) spd = std::min(spd, near_outer_wall ? 18 : 23);
            if (nose_up > 15.0) return emit_hunt(-28, 0);
            if (nose_up > 7.0) spd = std::min(spd, 20);
            turn_lock_until = -1;
            return emit_hunt(advance(spd), trim);
        }

        // Mask the side of the turn briefly, in addition to the rear return above.
        const bool ignore_left = (now_ms < avoid_ignore_until && avoid_ignore_dir > 0);
        const bool ignore_right = (now_ms < avoid_ignore_until && avoid_ignore_dir < 0);
        const int eff_fl = ignore_left ? 7944 : fl;
        const int eff_fr = ignore_right ? 7944 : fr;
        const int eff_sl = ignore_left ? 7944 : sl;
        const int eff_sr = ignore_right ? 7944 : sr;

        // Post-retreat cliff re-lock guard: right after bouncing off a cliff, avoid spinning
        // straight back toward the cliff if an opponent is hanging off that edge.
        const bool cliff_guarded = (now_ms < cliff_guard_until);
        const bool facing_old_cliff = cliff_guarded &&
            std::abs(heading_error(last_cliff_yaw, att.yaw)) <= 55. && ir.front_h() >= 11000;

        // Rear-wedge tailgate detector (catches opponent pushing our rear inside < 8 cm IR dead-zone,
        // where rear_low reads ~12000-17000 while rear_high dips <= 10500!).
        const bool rear_tailgate = now_ms >= avoid_ignore_until && clear_to_steer && f < 16500 && ir.rear_l() >= 11800 &&
            ir.rear_h() > 0 && (ir.rear_l() - ir.rear_h()) >= 3200;
        if (rear_tailgate) {
            rear_tailgate_ms += step_dt_ms;
            if (rear_tailgate_ms >= 100) {
                rear_tailgate_ms = 0;
                turn_dir = (eff_sl >= eff_sr) ? 1 : -1;
                turn_lock_until = now_ms + 300;
                return emit_hunt(0, turn_dir * 48);
            }
        } else {
            rear_tailgate_ms = std::max(0, rear_tailgate_ms - 2 * step_dt_ms);
        }

        // Diagonal front target: smooth forward curve at edge-safe speed.
        if (!wall_without_pair && !facing_old_cliff && (eff_fl >= 19500 || eff_fr >= 19500)) {
            const int want = (eff_fl >= eff_fr) ? 1 : -1;
            if (now_ms >= turn_lock_until) {
                turn_dir = want;
                turn_lock_until = now_ms + 160;
            }
            const int speed = near_outer_wall ? govern_forward(175, 18, enc.valid, enc.avg_rpm()) : 26;
            return emit_hunt(advance(speed), turn_dir * (fast_turn ? 38 : 28));
        }

        // Follow the 2025 car's sector priority: finish front and diagonal acquisition
        // before taking a side target. Use a small forward arc for a clear front-side
        // return and a stronger pivot for rearward or overlapping sectors.
        const int best_off_axis = std::max({eff_sl, eff_sr, rr});
        const int off_axis_thresh = cliff_guarded ? 24000 : 20000;
        const int pivot_pwm = fast_turn ? 62 : (near_outer_wall ? 40 : 48);
        const bool separate_side_targets = ir.left_h_rear() > 0 || ir.right_h_rear() > 0;
        if (best_off_axis >= off_axis_thresh) {
            if (now_ms >= turn_lock_until) {
                if (eff_sl >= eff_sr && eff_sl >= rr) turn_dir = 1;
                else if (eff_sr > eff_sl && eff_sr >= rr) turn_dir = -1;
                else turn_dir = (eff_sl >= eff_sr) ? 1 : -1;
                turn_lock_until = now_ms + 240;
            }
            const bool left = turn_dir > 0;
            if (separate_side_targets && clear_to_steer && !facing_old_cliff && !wall_without_pair &&
                !(left ? ignore_left : ignore_right)) {
                const int front_side = left ? ir.left_h_front() : ir.right_h_front();
                const int rear_side = left ? ir.left_h_rear() : ir.right_h_rear();
                if (front_side >= off_axis_thresh && front_side + 1500 >= best_off_axis &&
                    front_side >= rear_side + 1500) {
                    const int speed = advance(near_outer_wall ? govern_forward(175, 17, enc.valid, enc.avg_rpm()) : 26);
                    const int trim = std::min(speed, fast_turn ? 18 : (near_outer_wall ? 8 : 10));
                    return emit_hunt(speed, turn_dir * trim);
                }
            }
            return emit_hunt(0, turn_dir * pivot_pwm);
        }

        if (now_ms < turn_lock_until) {
            return emit(0, turn_dir * (near_outer_wall ? 36 : 40));
        }

        // In open patrol, crisply align the nose to a scoring block (carrying 15 fps camera
        // bearing across the 67 ms inter-frame gap). Edge & own-block guards still dominate.
        if (!wide_outer_wall && !near_outer_wall && now_ms < scoring_seen_until) {
            const int trim = std::clamp(
                static_cast<int>(std::lround(.42 * last_scoring_bearing - .05 * att.yaw_rate)),
                -15, 15);
            return emit_hunt(advance(angled_outer_wall ? 20 : 24), trim);
        }

        // Diagonal straight runs form a diamond. A near diagonal and the same-side
        // front-side probe must agree before starting a quarter turn at that wall.
        if (deck_step == DeckStep::patrol_turn) {
            if (!turn_done(att, 8.) && now_ms - step_since < 560)
                return emit(0, turn_dir * 34);
            deck_step = DeckStep::hunt;
        }
        const double first_diagonal = *boot_yaw + 45.;
        const double heading = first_diagonal + 90. *
            std::round(heading_error(att.yaw, first_diagonal) / 90.);
        // At the diagonal patrol heading the forward diagonal is mounted closer
        // to the wall than the side-front probe. A much stronger side-front
        // return can be an opponent alongside, even with both probes seeing it.
        const int wall_tolerance = std::abs(heading_error(heading, att.yaw)) > 8. ? 1300 : 450;
        const auto side_wall_return = [wall_tolerance](int diagonal, int side_front) {
            return diagonal >= 14500 && side_front >= 13700 && diagonal + wall_tolerance >= side_front
                ? std::min(diagonal, side_front) : 0;
        };
        const int left_wall_return = side_wall_return(fl, ir.left_h_front());
        const int right_wall_return = side_wall_return(fr, ir.right_h_front());
        const bool side_confirms_wall = std::max(left_wall_return, right_wall_return) > 0;
        if (side_confirms_wall || wide_outer_wall) {
            const int dir = side_confirms_wall ? (right_wall_return >= left_wall_return ? 1 : -1)
                                               : (ir.right() >= ir.left() ? 1 : -1);
            opening_patrol = false;
            deck_step = DeckStep::patrol_turn;
            start_turn(heading + dir * 90., dir, now_ms);
            return emit(0, dir * 34);
        }
        // The start is near a corner. Aim the first straight leg toward the
        // middle of a side, then use the four diagonal headings for the loop.
        const double inward = heading_error(*boot_yaw + 180., heading);
        const double approach = opening_patrol && std::abs(inward) <= 50. ? std::copysign(14., inward) : 0.;
        const double error = heading_error(heading + approach, att.yaw);
        if (std::abs(error) > 18.) {
            const int dir = error > 0. ? 1 : -1;
            deck_step = DeckStep::patrol_turn;
            start_turn(heading + approach, dir, now_ms);
            return emit(0, dir * 34);
        }
        const int trim = std::clamp(static_cast<int>(std::lround(.58 * error - .07 * att.yaw_rate)), -7, 7);
        const bool angled_wall_hint = fh >= 11200 && live_diagonal >= 15000;
        return emit(advance(near_outer_wall || angled_wall_hint ? 17 : 22), trim);
    }

    // -------------------------------------------------------------------------
    // 3. RECOVER: scan -> square rear perpendicular using fl-fr -> climb -> deck.
    // -------------------------------------------------------------------------
    arena::Action step_recover(int now_ms, const Attitude& att, const EdgeInputs& edges, const EncoderState& enc) {
        const int elapsed = now_ms - step_since;
        const bool level = std::abs(att.pitch) < 5.5 && std::abs(att.roll) < 7.0;
        const bool front_probe_missing = edges.front_left < 0 || edges.front_right < 0;
        const bool rear_grounded = edges.supported() || (edges.both_front_offline() && edges.rear_supported());

        if (rec_step == RecStep::dismount) {
            // Actively drive downhill off the stage rim onto the flat floor lane so we never
            // spin in place high-centered at roll = +-16 deg!
            const bool flat_now = std::abs(att.roll) < 6.0 && std::abs(att.pitch) < 6.5;
            if (flat_now) {
                if (edges.supported() && !ir.floor_signature() && !ir.any_lip() && ir.front_h() < 20000) {
                    enter_deck(now_ms);
                    return emit(0, 0);
                }
                rec_step = RecStep::scan;
                step_since = now_ms;
                scan_swept = 0.;
                scan_stuck_ms = 0;
                return emit(0, scan_dir * 34);
            }
            if (elapsed >= 650) {
                rec_step = RecStep::scan;
                step_since = now_ms;
                scan_swept = 0.;
                scan_stuck_ms = 0;
                return emit(0, scan_dir * 34);
            }
            if (std::abs(att.roll) >= 8.5) {
                const int down_dir = (att.roll < 0.) ? 1 : -1;
                return emit(40, down_dir * 34);
            }
            return emit(ir.front_h() >= 28000 ? -44 : 44, 0);
        }

        if (rec_step == RecStep::scan) {
            if (std::abs(att.roll) >= 11.0 && std::abs(att.yaw_rate) < 16.0) {
                scan_stuck_ms += step_dt_ms;
                if (scan_stuck_ms >= 220) {
                    scan_stuck_ms = 0;
                    rec_step = RecStep::dismount;
                    step_since = now_ms;
                    const int down_dir = (att.roll < 0.) ? 1 : -1;
                    return emit(40, down_dir * 34);
                }
            } else {
                scan_stuck_ms = std::max(0, scan_stuck_ms - step_dt_ms);
            }
            if (ir.rear_climb_lip()) {
                begin_square(now_ms);
                return emit(0, 0);
            }
            if (auto lip = ir.lip_heading()) {
                const double delta = std::remainder(*lip - 180., 360.);
                const int dir = (delta >= 0.) ? 1 : -1;
                rec_step = RecStep::align_turn;
                start_turn(att.yaw + delta, dir, now_ms);
                return emit(0, dir * 34);
            }
            // Boxed in a deep outer corner facing a flat outer wall (both diagonals matched!)
            // with no stage lip behind us -> immediately shift out into the straight lane!
            if (ir.front_wall() && ir.fl() >= 18000 && ir.fr() >= 18000 &&
                std::abs(ir.fl() - ir.fr()) <= 5000 && ir.rear_h() > 0 && ir.rear_h() < 14000) {
                if (const int cdir = corner_escape_dir(front_probe_missing, 20000); cdir != 0) {
                    return start_corner_shift(cdir, att, now_ms);
                }
            }
            if (scan_swept >= 340. || elapsed >= 1800) {
                rec_step = RecStep::lane_shift;
                step_since = now_ms;
                scan_swept = 0.;
                return emit(ir.front_wall() ? -42 : 26, 0);
            }
            return emit(0, scan_dir * 34);
        }

        if (rec_step == RecStep::align_turn) {
            const double err = heading_error(turn_target, att.yaw);
            const double projected = err - 0.06 * att.yaw_rate;
            if (std::abs(err) <= 8. || (projected * turn_dir <= 0. && std::abs(err) < 30.) || elapsed >= 1050) {
                if (ir.rear_climb_lip() || ir.front_wall()) {
                    begin_square(now_ms);
                    return emit(0, 0);
                }
                rec_step = RecStep::scan;
                step_since = now_ms;
                scan_swept = 0.;
                return emit(0, scan_dir * 34);
            }
            return emit(0, turn_dir * 34);
        }

        if (rec_step == RecStep::square_up) {
            // Equal diagonal returns do not prove perpendicular alignment at
            // a corner or next to another car. Settle on an IMU cardinal.
            const double error = square_error(att);
            const bool heading_ready = aligned(error, att.yaw_rate);
            // Enter the run-up from the rear probe's near dead zone only
            // with a clear height difference and the outer wall opposite it.
            const bool close_lip = ir.rear_h() > 0 && ir.rear_h() <= 11500 &&
                ir.rear_l() - ir.rear_h() >= 10000 && ir.rear_l() >= 18000 && ir.front_wall();
            const bool sees_lip = ir.rear_climb_lip() || close_lip;
            if (heading_ready && level) {
                if (const int cdir = corner_escape_dir(front_probe_missing); cdir != 0) {
                    return start_corner_shift(cdir, att, now_ms);
                }
                // The lower and upper rear returns distinguish the stage lip.
                if (sees_lip) {
                    if (aligned_since < 0) aligned_since = now_ms;
                    if (now_ms - aligned_since >= 60) {
                        rec_step = RecStep::run_up;
                        step_since = now_ms;
                        aligned_since = -1;
                    }
                    return emit(0, 0);
                }
                if (!ir.front_wall() && elapsed >= 220) {
                    rec_step = RecStep::scan;
                    step_since = now_ms;
                    scan_swept = 0.;
                    return emit(0, scan_dir * 34);
                }
            }
            aligned_since = -1;
            if (elapsed >= 1250) {
                rec_step = RecStep::lane_shift;
                step_since = now_ms;
                scan_dir = (ir.right() >= ir.left()) ? 1 : -1;
                return emit(0, scan_dir * 32);
            }
            return emit(0, heading_ready ? 0 : square_trim(error, att.yaw_rate));
        }

        if (rec_step == RecStep::corner_turn) {
            const double err = heading_error(corner_drive_yaw, att.yaw);
            if (level && std::abs(err) <= 7. && std::abs(att.yaw_rate) <= 30.) {
                rec_step = RecStep::corner_drive;
                step_since = now_ms;
                return emit(32, 0);
            }
            if (elapsed >= 1050) {
                rec_step = RecStep::scan;
                step_since = now_ms;
                scan_swept = 0.;
                return emit(0, scan_dir * 34);
            }
            // Pull away from the outer wall to leave room for the nose to swing.
            const int pull_back = (ir.front_h() >= 30000 && elapsed < 200) ? -14 : 0;
            return emit(pull_back, square_trim(err, att.yaw_rate));
        }

        if (rec_step == RecStep::corner_drive) {
            // Never drive forward off a stage cliff if already on stage!
            if (edges.front_lost() && std::abs(att.pitch) < 8. && std::abs(att.roll) < 9.) {
                enter_deck(now_ms);
                deck_step = DeckStep::retreat;
                return emit(-100, 0);
            }
            // Drive parallel down the open 70 cm floor lane away from the corner outer wall until
            // rear_h < 13500 (>= ~40 cm safely inside the straight stage edge!), then turn 90 deg
            // back to put our rear squarely against the clean straight stage edge!
            const bool clear_of_corner = (elapsed >= 240 && ir.rear_h() > 0 && ir.rear_h() < 13500);
            const bool front_obstacle = front_probe_missing
                ? std::min(ir.front_h(), ir.front_l()) >= 24000 : ir.front_wall();
            const bool blocked_ahead = elapsed >= 120 && (front_obstacle || ir.front_lip());
            if (clear_of_corner || elapsed >= 780 || blocked_ahead) {
                const int back_dir = -corner_shift_dir;
                rec_step = RecStep::align_turn;
                start_turn(corner_drive_yaw + back_dir * 90., back_dir, now_ms);
                return emit(0, back_dir * 34);
            }
            const double err = heading_error(corner_drive_yaw, att.yaw);
            const int trim = std::clamp(static_cast<int>(std::lround(0.65 * err - 0.12 * att.yaw_rate)), -12, 12);
            return emit(32, trim);
        }

        if (rec_step == RecStep::run_up) {
            // Never drive forward off a stage cliff if we already climbed up!
            if (edges.front_lost() && std::abs(att.pitch) < 8. && std::abs(att.roll) < 9.) {
                enter_deck(now_ms);
                deck_step = DeckStep::retreat;
                return emit(-100, 0);
            }
            const double error = square_error(att);
            if (std::abs(error) > 4.) {
                begin_square(now_ms);
                return emit(0, square_trim(error, att.yaw_rate));
            }
            // Leave room to straighten when a diagonal is down and the stage is close.
            const bool near_lip = (ir.fl() == 0 || ir.fr() == 0) && ir.rear_l() >= 42000;
            const bool done_dist = elapsed >= 520 || (ir.front_h() >= 34000 && !near_lip);
            if (done_dist || aligned_since >= 0) {
                if (!ir.rear_climb_lip()) {
                    if (const int cdir = corner_escape_dir(front_probe_missing); cdir != 0) {
                        return start_corner_shift(cdir, att, now_ms);
                    }
                    rec_step = RecStep::lane_shift;
                    step_since = now_ms;
                    scan_dir = (ir.right() >= ir.left()) ? 1 : -1;
                    return emit(0, scan_dir * 32);
                }
                if (!level || !aligned(error, att.yaw_rate)) {
                    aligned_since = -1;
                    if (elapsed >= 760) begin_square(now_ms);
                    return emit(0, square_trim(error, att.yaw_rate));
                }
                if (aligned_since < 0) aligned_since = now_ms;
                if (now_ms - aligned_since < 50) return emit(0, 0);
                rec_step = RecStep::climb;
                step_since = now_ms;
                saw_pitch = false;
                level_since = -1;
                rim_straddle_ms = 0;
                climb_yaw = *square_yaw;
                return emit(-44, climb_trim(att, rear_grounded));
            }
            const int trim = std::clamp(static_cast<int>(std::lround(.8 * error - .1 * att.yaw_rate)), -10, 10);
            return emit(20, trim);
        }

        if (rec_step == RecStep::climb) {
            if (att.pitch >= 8.0) saw_pitch = true;
            if (elapsed >= 650 && !saw_pitch && !ir.rear_climb_lip()) {
                rec_step = RecStep::scan;
                step_since = now_ms;
                scan_swept = 0.;
                return emit(0, scan_dir * 30);
            }
            // On the floor facing the outer wall, front_h >= 22000 AND both diagonals >= 16000;
            // on the stage, either front_h < 22000 (open) or diagonals < 16000 (past an opponent)!
            const bool on_stage_sensors = !ir.floor_signature() && !ir.any_lip() &&
                (ir.front_h() < 22000 || (ir.fl() < 16000 && ir.fr() < 16000));
            const bool rear_only_landing = saw_pitch && edges.both_front_offline() && edges.rear_supported() &&
                elapsed >= 500 && !ir.rear_climb_lip();
            const bool landing_support = edges.supported() || rear_only_landing;
            if (saw_pitch && elapsed >= 460 && level && landing_support && on_stage_sensors) {
                if (level_since < 0) level_since = now_ms;
                if (now_ms - level_since >= 50) {
                    rec_step = RecStep::roll_in;
                    step_since = now_ms;
                    return emit(govern_reverse(145, 32, enc.valid, enc.avg_rpm()), 0);
                }
                return emit(govern_reverse(145, 32, enc.valid, enc.avg_rpm()), climb_trim(att, rear_grounded));
            } else {
                level_since = -1;
            }
            const double yaw_error = std::abs(heading_error(climb_yaw, att.yaw));
            const bool sideways_lean = std::abs(att.roll) >= 12. && !landing_support;
            rim_straddle_ms = sideways_lean ? rim_straddle_ms + step_dt_ms : 0;
            // A single roll spike or a falling pitch can be part of landing.
            const double stalled_yaw_limit = front_probe_missing ? 30. : 17.;
            const bool caught_rim = saw_pitch && !landing_support &&
                ((elapsed >= 330 && rim_straddle_ms >= 130) ||
                 (elapsed >= 540 && yaw_error >= stalled_yaw_limit && std::abs(att.yaw_rate) <= 35.) ||
                 (elapsed >= 880 && !level && std::abs(att.pitch_rate) < 12.));
            if (caught_rim || elapsed >= 1450) {
                // All probes can lose range while the chassis finishes cresting the lip.
                if (elapsed < 1450 && on_stage_sensors && yaw_error < 16. &&
                    std::abs(att.pitch) < 12. && std::abs(att.roll) < 9.) {
                    return emit(-34, 0);
                }
                // If we already crested onto the stage right as the timer expired, roll in
                // cleanly instead of running unload (+62% forward straight back off the cliff!).
                if (level && landing_support && on_stage_sensors) {
                    rec_step = RecStep::roll_in;
                    step_since = now_ms;
                    return emit(-34, 0);
                }
                ++climb_fails;
                rec_step = RecStep::unload;
                step_since = now_ms;
                return emit(level && ir.front_h() >= 33500 ? 0 : 48, 0);
            }
            const int pwm = (elapsed > 950) ? -48 : -44;
            return emit(pwm, climb_trim(att, rear_grounded));
        }

        if (rec_step == RecStep::roll_in) {
            if (floor_lane_confirmed(edges)) {
                rec_step = RecStep::scan;
                step_since = now_ms;
                scan_swept = 0.;
                return emit(0, scan_dir * 34);
            }
            if (edges.rear_lost() || std::max(ir.left_h(), ir.right_h()) >= 17500 || elapsed >= 120) {
                rec_step = RecStep::brake;
                step_since = now_ms;
                return emit(should_brake_reverse(enc, 0) ? 22 : 0, 0);
            }
            return emit(govern_reverse(145, 32, enc.valid, enc.avg_rpm()), climb_trim(att, edges.supported()));
        }

        if (rec_step == RecStep::brake) {
            if (should_brake_reverse(enc, elapsed)) return emit(22, 0);
            const int dir = (ir.right() >= ir.left()) ? 1 : -1;
            rec_step = RecStep::turn_center;
            start_turn(att.yaw + dir * 145., dir, now_ms);
            return emit(0, dir * 38);
        }

        if (rec_step == RecStep::turn_center) {
            if (floor_lane_confirmed(edges) && std::abs(att.pitch) < 8. && std::abs(att.roll) < 9.) {
                enter_recover(now_ms);
                return emit(0, 0);
            }
            if (edges.front_lost() && elapsed >= 220) {
                enter_deck(now_ms);
                deck_step = DeckStep::retreat;
                return emit(-100, 0);
            }
            if (turn_done(att, 14.) || elapsed >= 950 ||
                (elapsed >= 340 && ir.front() >= 24000)) {
                enter_deck(now_ms);
                return emit(22, 0);
            }
            return emit(0, turn_dir * 38);
        }

        if (rec_step == RecStep::unload) {
            if (edges.front_lost() && edges.rear_supported() &&
                std::abs(att.pitch) < 8. && std::abs(att.roll) < 9.) {
                enter_deck(now_ms);
                deck_step = DeckStep::retreat;
                return emit(-100, 0);
            }
            // Never blast +62% forward if we are actually flat on the open stage!
            if (edges.supported() && std::abs(att.pitch) < 6. && std::abs(att.roll) < 7. &&
                !ir.floor_signature() && !ir.any_lip() && ir.front_h() < 20000) {
                enter_deck(now_ms);
                return emit(0, 0);
            }
            if (!level) {
                if (elapsed < 550) return emit(48, 0);
                rec_step = RecStep::dismount;
                step_since = now_ms;
                return emit(38, 0);
            }
            if (elapsed < 220 && ir.front_h() < 31000) return emit(62, 0);
            if (climb_fails >= 1) {
                if (const int cdir = corner_escape_dir(front_probe_missing, 14200); cdir != 0) {
                    climb_fails = 0;
                    return start_corner_shift(cdir, att, now_ms);
                }
            }
            if (climb_fails >= 2) {
                climb_fails = 0;
                rec_step = RecStep::lane_shift;
                step_since = now_ms;
                scan_dir = -scan_dir;
                return emit(0, scan_dir * 32);
            }
            rec_step = RecStep::scan;
            step_since = now_ms;
            scan_dir = -scan_dir;
            scan_swept = 0.;
            return emit(0, scan_dir * 26);
        }

        // RecStep::lane_shift: turn parallel to stage wall & cruise gently 600 ms to a fresh straight edge!
        if (edges.front_lost() && std::abs(att.pitch) < 8. && std::abs(att.roll) < 9.) {
            enter_deck(now_ms);
            deck_step = DeckStep::retreat;
            return emit(-100, 0);
        }
        if (elapsed < 550 && (ir.front_wall() || ir.rear_lip())) {
            return emit(0, scan_dir * 32);
        }
        if (elapsed < 1050) {
            if (ir.front_wall()) {
                rec_step = RecStep::scan;
                step_since = now_ms;
                scan_swept = 0.;
                return emit(0, scan_dir * 30);
            }
            return emit(19, 0);
        }
        rec_step = RecStep::scan;
        step_since = now_ms;
        scan_swept = 0.;
        return emit(0, scan_dir * 28);
    }

    // Simple IMU-free fallback if IMU wire is ever broken.
    arena::Action fallback_no_imu(const EdgeInputs& edges) {
        if (edges.front_lost()) return emit(-90, 0);
        if (edges.rear_lost()) return emit(80, 0);
        if (ir.front() >= 18500) return emit(42, 0);
        if (ir.fl() >= 19500) return emit(22, 26);
        if (ir.fr() >= 19500) return emit(22, -26);
        if (ir.left() >= 20000) return emit(0, 36);
        if (ir.right() >= 20000) return emit(0, -36);
        return emit(22, 0);
    }

    arena::Action control(const arena::Observation& obs, const EncoderState& enc) {
        ir.update(obs);
        const EdgeInputs edges = read_edges(obs);

        if (last_now_ms < 0 || obs.now_ms - last_now_ms > 600) {
            reset_state(obs.now_ms);
            step_dt_ms = 10;
        } else {
            step_dt_ms = std::clamp(obs.now_ms - last_now_ms, 5, 60);
        }
        last_now_ms = obs.now_ms;

        const auto* imu = obs.latest("imu/body");
        const auto att = imu && obs.now_ms - imu->at_ms <= 60 ? attitude(imu) : std::nullopt;
        if (!att) return fallback_no_imu(edges);
        if (!boot_yaw) {
            boot_yaw = att->yaw;
            climb_yaw = att->yaw;
        }

        if (has_prev_yaw) {
            scan_swept += std::abs(std::remainder(att->yaw - prev_yaw, 360.));
        }
        prev_yaw = att->yaw;
        has_prev_yaw = true;

        // If capsized on roof/side, stop spinning wheels so we protect cables and let crew reset cleanly.
        if (!att->upright()) {
            if (capsized_since < 0) capsized_since = obs.now_ms;
            if (obs.now_ms - capsized_since >= 350) return emit(0, 0);
        } else {
            capsized_since = -1;
        }

        switch (mode) {
            case Mode::launch:  return step_launch(obs, *att, edges, enc);
            case Mode::deck:    return step_deck(obs, *att, edges, enc);
            case Mode::recover: return step_recover(obs.now_ms, *att, edges, enc);
        }
        return emit(0, 0);
    }

    static double motor_bus_current(double duty, double signed_rpm, double bus_voltage) {
        constexpr double winding_ohms = 24. / 91.;
        constexpr double back_emf_volts_per_rpm = (24. - 1.4 * winding_ohms) / 1100.;
        return duty * std::max(0., (duty * bus_voltage - back_emf_volts_per_rpm * signed_rpm) / winding_ohms);
    }

    double estimate_pack_current(const arena::Action& action, const EncoderState& enc,
                                 double scale, double budget_amps) const {
        // Estimate draw at the budget's loaded voltage. Ignoring harness drop adds headroom.
        const double bus_voltage = 25.2 - .096 * budget_amps;
        const auto side = [&](double command, double rpm) {
            const double duty = std::abs(command) * scale;
            const double rear_speed = enc.valid ? rpm * std::copysign(1., command) - 30. : -1100.;
            // Allow the unsensed front wheel to lag its rear wheel or still be turning in reverse.
            const double front_speed = std::min(rear_speed, .70 * rear_speed) - 40.;
            return motor_bus_current(duty, rear_speed, bus_voltage) +
                   motor_bus_current(duty, front_speed, bus_voltage);
        };
        return .8 + side(action.left, enc.left_rpm) + side(action.right, enc.right_rpm);
    }

    arena::Action protect_pack(arena::Action action, const EncoderState& enc) {
        // Preserve brief launch and edge-braking bursts. Reduce only sustained estimated overload.
        constexpr double warning_amps = 44.;
        constexpr double target_amps = 40.;
        if (estimate_pack_current(action, enc, 1., warning_amps) > warning_amps) {
            const double burst_ms = estimate_pack_current(action, enc, 1., 70.) > 70. ? 20. : 60.;
            overload = std::min(1., overload + step_dt_ms / burst_ms);
        } else {
            overload = std::max(0., overload - step_dt_ms / 100.);
        }
        if (overload < 1. - 1e-9) return action;
        double allowed = 0.;
        double requested = 1.;
        for (int i = 0; i < 12; ++i) {
            const double scale = .5 * (allowed + requested);
            if (estimate_pack_current(action, enc, scale, target_amps) <= target_amps) allowed = scale;
            else requested = scale;
        }
        action.left *= allowed;
        action.right *= allowed;
        return action;
    }

public:
    void init(const arena::Config& cfg) {
        own_tag_id = cfg.team == "blue" ? 1 : 2;
        reset_state(cfg.started_ms);
    }

    arena::Action step(const arena::Observation& obs) {
        const EncoderState enc = read_encoders(obs);
        return protect_pack(control(obs, enc), enc);
    }
};
}

int main() {
    LowProfileBot bot;
    return arena::run(bot);
}
