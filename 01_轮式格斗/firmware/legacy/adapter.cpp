#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <optional>

#include "bot.hpp"

extern "C" {
#include "main_task.h"
#include "JY901S.h"
#include "MotorDriver.h"
#include "Task_ADC.h"
#include "Task_Usart.h"

TIM_HandleTypeDef htim2{2}, htim6{TIM6}, htim7{TIM7};
ADC_HandleTypeDef hadc1{0}, hadc3{10};
float start_angle_z, car_angle, chanzi_angle;
uint32_t distance, distance_2, distance_3, distance_4;
int camera_sign_new = -1;
}

namespace {
void* scheduler;
uint32_t now, resume_at;
int selected_camp, last_camera_stamp = -1;
std::array<int, 4> pwm{};
std::array<int, 5> gpio{};
std::array<uint16_t, 12> analog{};

#if ARENA_2025_NEUTRAL_OPENING
constexpr double rad_to_deg = 180. / 3.141592653589793;
constexpr double wall_mm = 1900.;
constexpr double right_laser_offset_mm = 123.;
constexpr double rear_laser_offset_mm = 144.;
// Intrinsics of the 2025 forward tag camera (320 x 240 pixels).
constexpr double camera_center_x = 159.5;
constexpr double camera_focal_px = 154.63;
double yaw_rate = 0.;
std::optional<double> neutral_heading;
uint32_t neutral_seen_at = 0;
bool imu_seen = false;
bool opening_finished = false;
bool optical_fresh = false;
bool recovering = false;
int front_gray = 0;
int roll = 0;
uint32_t stage_evidence_ms = 0U;
uint32_t stuck_since = 0U;
uint32_t escape_until = 0U;
double escape_direction = 0.;

struct WallClearance {
    double forward = 0.;
    double rearward = 0.;
    bool known = false;

    bool outside() const { return known && std::min(forward, rearward) < -95.; }
};

WallClearance wall_clearance(uint32_t ahead, double ahead_offset, uint32_t behind, double behind_offset) {
    const double yaw = JY901_data.angle.angle[2] / rad_to_deg;
    const double projection = std::max(std::abs(std::cos(yaw)), std::abs(std::sin(yaw)));
    const double a = (ahead + ahead_offset) * projection;
    const double b = (behind + behind_offset) * projection;
    // A close opponent or block can give one short range. Accept wall positions
    // only when the opposing rays together span the known 3.8 m arena.
    if (ahead >= 4500U || behind >= 4500U || projection < .94 || std::abs(a+b-3800.) > 125.)
        return {};
    return {a - 700., b - 700., true};
}

WallClearance longitudinal_clearance() {
    if (std::abs(chanzi_angle - car_angle) > 10.f) return {};
    return wall_clearance(distance_4, 123., distance_3, rear_laser_offset_mm);
}

WallClearance lateral_clearance() {
    return wall_clearance(distance, right_laser_offset_mm, distance_2, right_laser_offset_mm);
}

void check_stage_estimate() {
    const auto fore_aft = longitudinal_clearance();
    const auto side = lateral_clearance();
    const bool outside = fore_aft.outside() || side.outside();
    const bool inside = fore_aft.known && side.known &&
        std::min({fore_aft.forward, fore_aft.rearward, side.forward, side.rearward}) > 170.;
    const bool level = std::abs(car_angle) <= 12.f && std::abs(roll) < 1500;
    const bool leaving = now_stage && outside && front_gray < 4100;
    const bool entering = !now_stage && inside && front_gray > 6700 &&
         std::count(gpio.begin(), gpio.begin()+4, 0) >= 3;
    if (!optical_fresh || !level || !(entering || leaving)) {
        stage_evidence_ms = 0;
    } else if (++stage_evidence_ms >= (leaving ? 90U : 45U)) {
        now_stage = entering;
        stage_evidence_ms = 0;
    }
}

arena::Action limit_edge_speed(arena::Action action) {
    if (!opening_finished || !optical_fresh) return action;
    const double forward = (action.left + action.right) * .5;
    if (!now_stage || recovering) {
        // Corner falls can leave one axle hanging on the deck. A pivot
        // cannot free it. Roll down the slope before resuming ramp search.
        const bool stuck = std::abs(car_angle) >= 11.f && std::abs(car_angle) <= 38.f &&
            std::abs(roll) < 2200 && std::abs(yaw_rate) < 24. &&
            std::abs(action.left-action.right) > .32 && std::abs(forward) < .12;
        if (std::abs(car_angle) < 8.f) escape_until = 0U;
        if (now < escape_until) return {escape_direction, escape_direction, action.lift};
        if (!stuck) {
            stuck_since = 0U;
        } else if (!stuck_since) {
            stuck_since = now;
        } else if (now - stuck_since >= 240U) {
            escape_direction = car_angle < 0.f ? .33 : -.33;
            escape_until = now + 320U;
            stuck_since = 0U;
            return {escape_direction, escape_direction, action.lift};
        }
        return action;
    }
    stuck_since = escape_until = 0U;
    if (std::abs(car_angle) > 14.f) return action;
    const bool front_lost = gpio[2] || gpio[3];
    const bool rear_lost = gpio[0] || gpio[1];
    const auto clearance = longitudinal_clearance();
    double limit = 1.;
    if (forward > 0.) {
        // Use the median of all three probes. The centre logo and one
        // transient reflection therefore cannot impose full braking.
        const bool clear_in_front = clearance.known && clearance.forward > 320.;
        if (!clear_in_front && front_gray < 6900)
            limit = .37 + .31 * std::clamp((front_gray - 3300.) / 3600., 0., 1.);
        if (clearance.known && clearance.forward < 220.)
            limit = std::min(limit, .28 + .40 * std::clamp(clearance.forward / 220., 0., 1.));
        if (front_lost && front_gray < 4800) {
            if (gpio[2] && gpio[3] && !rear_lost) return {-.20, -.20, action.lift};
            limit = std::min(limit, .16);
        }
    } else if (forward < 0.) {
        if (clearance.known && clearance.rearward < 180.)
            limit = std::min(limit, .25 + .28 * std::clamp(clearance.rearward / 180., 0., 1.));
        if (rear_lost && front_gray < 6200 && (!clearance.known || clearance.rearward < 170.))
            limit = std::min(limit, .30);
    }
    const double peak = std::max(std::abs(action.left), std::abs(action.right));
    if (peak > limit) {
        action.left *= limit / peak;
        action.right *= limit / peak;
    }
    return action;
}

bool opening_on_deck(bool allow_one_rear = false) {
    const bool rear_supported = allow_one_rear ? !gpio[0] || !gpio[1] : !gpio[0] && !gpio[1];
    return imu_seen && std::abs(car_angle) < 12.f && !gpio[2] && !gpio[3] && rear_supported;
}

double heading_error(double heading) {
    return std::remainder(heading - JY901_data.angle.angle[2], 360.);
}

void opening_charge(double error) {
    const double correction = .95 * error - .08 * yaw_rate;
    const int turn = int(std::lround(std::clamp(correction, -35., 35.)));
    const int reduction = int(std::lround(.90 * std::abs(error) + .06 * std::abs(yaw_rate)));
    const int drive = std::max(0, 52 - reduction);
    around_speed(drive + turn, drive - turn);
}

bool reentry_supported() {
    return optical_fresh && front_gray > 6200 && opening_on_deck() && std::abs(roll) < 1300;
}

bool needs_reentry() {
    if (!imu_seen || !optical_fresh || reentry_supported()) return false;
    return !now_stage || (front_gray < 4100 && (longitudinal_clearance().outside() || lateral_clearance().outside()));
}

std::optional<double> reentry_heading(double cardinal) {
    const auto fore = longitudinal_clearance();
    const auto side = lateral_clearance();
    const std::array<double, 4> headings{cardinal, cardinal + 180., cardinal - 90., cardinal + 90.};
    const std::array<double, 4> margins{
        fore.known ? fore.forward : 1000., fore.known ? fore.rearward : 1000.,
        side.known ? side.forward : 1000., side.known ? side.rearward : 1000.,
    };
    const auto nearest = std::min_element(margins.begin(), margins.end());
    if (*nearest < 75.) return headings[nearest - margins.begin()];
    // If an opposite pair cannot see both walls, the low ADC can still see the
    // deck lip below its high neighbour. Require a near wall on the other side.
    const std::array<int, 4> low{4, 0, 6, 2};
    const std::array<uint32_t, 4> wall{distance_4, distance_3, distance, distance_2};
    for (size_t i = 0; i < headings.size(); ++i) {
        const int channel = low[i];
        if (wall[i] > 40U && wall[i] < 680U && analog[channel] > 20000 &&
            analog[channel + 1] < 17500)
            return headings[i];
    }
    return std::nullopt;
}

enum class PivotSurface { floor, deck, opening };

bool reentry_pivot(double heading, PivotSurface surface) {
    const double initial_yaw = JY901_data.angle.angle[2];
    const double error = heading_error(heading);
    const int direction = error < 0. ? -1 : 1;
    const double angle = std::abs(error);
    const int turn = direction * (angle < 24. ? 24 : 35);
    const uint32_t started = now;
    while (now - started < 1150U && optical_fresh) {
        if (surface == PivotSurface::floor) {
            if (reentry_supported()) break;
        } else if (!opening_on_deck(surface == PivotSurface::opening) || std::abs(roll) >= 1300) {
            break;
        }
        const double turned = direction * std::remainder(JY901_data.angle.angle[2]-initial_yaw, 360.);
        const double coast = .055 * std::clamp(direction*yaw_rate, 0., 360.);
        if (angle <= 5. || turned+coast >= angle) return true;
        around_speed(turn, -turn);
        HAL_Delay(10);
    }
    stop();
    return false;
}

void turn_in_after_reentry(double outward_heading) {
    const auto fore_aft = longitudinal_clearance();
    const auto side = lateral_clearance();
    // Use opposing wall ranges to aim toward the centre when they are reliable.
    const double inward = fore_aft.known ? std::max(350., (fore_aft.rearward - fore_aft.forward) * .5) : 750.;
    const double left = side.known ? (side.rearward - side.forward) * .5 : 0.;
    reentry_pivot(outward_heading + std::atan2(left, -inward) * rad_to_deg, PivotSurface::deck);
}

bool reverse_onto_deck(double heading) {
    const uint32_t started = now;
    uint32_t supported = 0;
    const bool clearing_corner = lateral_clearance().outside();
    bool climbing_started = false;
    while (now - started < 1550U && optical_fresh) {
        if (reentry_supported()) {
            if (++supported >= 4) {
                now_stage = 1;
                turn_in_after_reentry(heading);
                return true;
            }
        } else {
            supported = 0;
        }
        const bool climbing = std::abs(car_angle) > 7.f;
        climbing_started = climbing_started || climbing;
        if ((now-started >= 220U && std::abs(heading_error(heading)) > 24. && !climbing) ||
            std::abs(roll) > 2400) break;
        if (clearing_corner && !climbing) {
            // Clear enough sideways space for a perpendicular approach to the
            // next edge. Do not drive all the way along the outside lane.
            const auto fore = longitudinal_clearance();
            if (fore.known && std::min(fore.forward, fore.rearward) > 160.) break;
        }
        back(supported ? -18 : climbing_started ? -32 : -25);
        HAL_Delay(10);
    }
    stop();
    return false;
}

bool recover_off_stage() {
    const double nearest = std::round(JY901_data.angle.angle[2] / 90.) * 90.;
    if (std::abs(heading_error(nearest)) <= 20.) {
        if (const auto heading = reentry_heading(nearest))
            return reentry_pivot(*heading, PivotSurface::floor) && reverse_onto_deck(*heading);
    }
    for (int step = 0; step < 4; ++step) {
        const double cardinal = nearest + 90. * step;
        if (!reentry_pivot(cardinal, PivotSurface::floor)) return false;
        if (const auto heading = reentry_heading(cardinal))
            return reentry_pivot(*heading, PivotSurface::floor) && reverse_onto_deck(*heading);
    }
    stop();
    return false;
}

void neutral_opening() {
    back(-21);
    HAL_Delay(1260);
    stop();
    HAL_Delay(80);

    const uint32_t scanning = now;
    while ((!neutral_heading || now - neutral_seen_at > 65U) &&
           now - scanning < 650U && !gpio[2] && !gpio[3]) {
        around_speed(35, -35);
        HAL_Delay(10);
    }

    const uint32_t advancing = now;
    // Briefly keep the last measured heading when the blade hides the tag.
    while (neutral_heading && now - advancing < 1250U && now - neutral_seen_at <= 250U &&
           !gpio[2] && !gpio[3] && camera_sign_new != selected_camp) {
        opening_charge(heading_error(*neutral_heading));
        HAL_Delay(10);
    }
    stop();
}
#endif

const arena::Sample* latest_at(const arena::Observation& current, const arena::Observation& previous,
                               const char* id, size_t size, int ms) {
    const auto entry = current.sensors.find(id);
    if (entry != current.sensors.end()) {
        for (auto it = entry->second.rbegin(); it != entry->second.rend(); ++it) {
            if (it->at_ms <= ms && (!size || it->values.size() == size)) return &*it;
        }
    }
    const auto* sample = previous.latest(id);
    return sample && (!size || sample->values.size() == size) ? sample : nullptr;
}

VOID WINAPI run_controller(LPVOID) {
    MoteorDriver_Init();
    // INIT supplies the same camp as the original start-side hand signal.
    camp = uint8_t(selected_camp);
    start_angle_z = JY901_data.angle.angle[2];
#if ARENA_2025_NEUTRAL_OPENING
    neutral_opening();
    opening_finished = true;
#else
    back(-21);
    HAL_Delay(1450);
    Turn_left(-36, 36);
    HAL_Delay(260);
    run_Forword(40);
    HAL_Delay(250);
#endif
    for (;;) {
#if ARENA_2025_NEUTRAL_OPENING
        if (needs_reentry()) {
            recovering = true;
            const bool reentered = recover_off_stage();
            recovering = false;
            if (!reentered) HAL_Delay(10);
            continue;
        }
#endif
        Main_task();
        HAL_Delay(1);
    }
}

uint32_t range(const arena::Sample* sample, size_t channel) {
    return sample && sample->values[channel] >= 0 ? uint32_t(sample->values[channel]) : 5000U;
}

void update_sensors(const arena::Observation& obs, const arena::Observation& previous, int ms) {
    if (const auto* s = latest_at(obs, previous, "adc/ring", 12, ms)) {
        std::copy(s->values.begin(), s->values.end(), analog.begin());
    }
    const auto* rear_edge = latest_at(obs, previous, "edge_yellow/rear", 2, ms);
    const auto* front_edge = latest_at(obs, previous, "edge/shovel", 2, ms);
    const auto* gray = latest_at(obs, previous, "gray/shovel", 3, ms);
    if (rear_edge) {
        gpio[0] = !rear_edge->values[0];
        gpio[1] = !rear_edge->values[1];
    }
    if (front_edge) {
        gpio[2] = !front_edge->values[0];
        gpio[3] = !front_edge->values[1];
    }
    if (gray) gpio[4] = gray->values[1] < 9000;
#if ARENA_2025_NEUTRAL_OPENING
    optical_fresh = gray && rear_edge && front_edge &&
        ms - std::min({gray->at_ms, rear_edge->at_ms, front_edge->at_ms}) <= 60;
    if (optical_fresh) {
        auto a = gray->values[0], b = gray->values[1], c = gray->values[2];
        front_gray = a+b+c-std::min({a,b,c})-std::max({a,b,c});
    }
#endif
    const auto* sides = latest_at(obs, previous, "laser/sides", 2, ms);
    const auto* fore_aft = latest_at(obs, previous, "laser/fore_aft", 2, ms);
    distance = range(sides, 1);
    distance_2 = range(sides, 0);
    distance_3 = range(fore_aft, 1);
    distance_4 = range(fore_aft, 0);
    if (const auto* s = latest_at(obs, previous, "imu/body", 6, ms)) {
        // The 2025 IMUs report nose-up as a positive angle.
        car_angle = -s->values[1] * .01f;
        JY901_data.angle.angle[0] = car_angle;
        JY901_data.angle.angle[2] = s->values[2] * .01f;
#if ARENA_2025_NEUTRAL_OPENING
        yaw_rate = s->values[5] * .01;
        roll = s->values[0];
        imu_seen = true;
#endif
    }
    if (const auto* s = latest_at(obs, previous, "imu/shovel", 6, ms)) {
        // Keep the zero correction applied by the real shovel's UART receiver.
        chanzi_angle = -s->values[1] * .01f + 2.5f;
    }
    if (const auto* s = latest_at(obs, previous, "tag/body", 0, ms); s && s->at_ms != last_camera_stamp) {
        const auto tag = arena::largest_april_tag(s);
        camera_sign_new = tag ? tag->id : -1;
        last_camera_stamp = s->at_ms;
#if ARENA_2025_NEUTRAL_OPENING
        if (!opening_finished) {
            if (const auto neutral = arena::largest_april_tag(s, 0); neutral && imu_seen) {
                double x = 0.;
                for (const auto& corner : neutral->corners) x += corner[0] * .25;
                const double bearing = std::atan2(camera_center_x - x, camera_focal_px) * rad_to_deg;
                neutral_heading = JY901_data.angle.angle[2] + bearing;
                neutral_seen_at = now;
            }
        }
#endif
    }
}

class Bot {
public:
    ~Bot() {
        if (controller) DeleteFiber(controller);
        if (scheduler) ConvertFiberToThread();
    }

    void init(const arena::Config& config) {
        selected_camp = config.team == "blue" ? 1 : 2;
        origin = config.started_ms;
        next_ms = origin;
        scheduler = ConvertThreadToFiber(nullptr);
        controller = CreateFiber(0, run_controller, nullptr);
        if (!scheduler || !controller) std::exit(3);
    }

    arena::Action step(const arena::Observation& obs) {
        for (int ms = next_ms; ms <= obs.now_ms; ++ms) {
            now = uint32_t(ms - origin);
            update_sensors(obs, previous, ms);
            hadc1.index = 0;
            hadc3.index = 10;
            HAL_TIM_PeriodElapsedCallback(&htim6);
            HAL_TIM_PeriodElapsedCallback(&htim7);
#if ARENA_2025_NEUTRAL_OPENING
            check_stage_estimate();
#endif
            if (now >= resume_at) SwitchToFiber(controller);
        }
        next_ms = obs.now_ms + 1;
        previous = obs;
        // The TIM2 period in the 2025 STM32 project is 100 counts.
        const arena::Action action{(pwm[2] - pwm[3]) * .01, (pwm[0] - pwm[1]) * .01, 0.};
#if ARENA_2025_NEUTRAL_OPENING
        return limit_edge_speed(action);
#else
        return action;
#endif
    }

private:
    void* controller = nullptr;
    int origin = 0, next_ms = 0;
    arena::Observation previous;
};
}

extern "C" {
uint32_t HAL_GetTick(void) { return now; }
void HAL_Delay(uint32_t duration) {
    resume_at = now + std::max(duration, 1U);
    SwitchToFiber(scheduler);
}

int HAL_GPIO_ReadPin(int port, int pin) {
    if (port == GPIOD) {
        if (pin == GPIO_PIN_1) return gpio[0];
        if (pin == GPIO_PIN_3) return gpio[1];
        return gpio[4];
    }
    return gpio[pin == GPIO_PIN_0 ? 2 : 3];
}

uint32_t HAL_ADC_GetValue(ADC_HandleTypeDef* adc) { return analog[adc->index++]; }
void arena_pwm(int channel, int duty) { pwm[channel] = duty; }
void Error_Handler(void) { std::exit(4); }
}

int main() {
    Bot bot;
    return arena::run(bot);
}
