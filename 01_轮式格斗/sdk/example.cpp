#include "bot.hpp"
#include <algorithm>

struct Example {
    arena::Config config;

    void init(const arena::Config& setup) { config = setup; }

    arena::Action step(const arena::Observation& o) {
        const int elapsed = o.now_ms - config.started_ms;
        if (elapsed < 1460) {
            const double drive = config.assist == "rear" ? -.96 : .96;
            return {drive, drive};
        }
        if (config.assist == "rear" && elapsed < 1990)
            return {-.48, .48};
        const auto* edge = o.latest("edge/shovel");
        if (edge && edge->values.size() == 2 && (!edge->values[0] || !edge->values[1]))
            return {-.55, -.55};
        const auto* adc = o.latest("adc/body");
        if (adc && adc->values.size() == 3 && adc->values[1] >= 18000) {
            const double correction = std::clamp((adc->values[2] - adc->values[0]) / 52000., -.35, .35);
            return {.48-correction, .48+correction};
        }
        return {.22, .48};
    }
};

int main() {
    Example bot;
    return arena::run(bot);
}
