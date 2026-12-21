#pragma once
#include <array>
#include <cstdlib>
#include <optional>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "uart.hpp"

namespace arena {
inline constexpr int max_sensors = 256;
// ADC observations carry up to four samples per installed sensor.
inline constexpr int max_sensor_rows = 4 * max_sensors;

struct Config {
    // shovel: fixed or passive (a free hinge).
    std::string team, assist, shovel;
    int started_ms = 0;
    std::string chassis, motor, battery;
    double inward_m = 0, lateral_m = 0;
    std::vector<std::string> sensor_ids;
};

struct Sample {
    int at_ms = 0;
    // A live camera may have an empty sample. Each detected tag uses nine integers.
    std::vector<int> values;
};

struct AprilTag {
    int id;
    std::array<std::array<int, 2>, 4> corners;
};

inline std::vector<AprilTag> april_tags(const Sample* sample) {
    std::vector<AprilTag> result;
    if (!sample || sample->values.size() % 9 != 0) return result;
    for (std::size_t i = 0; i < sample->values.size(); i += 9) {
        AprilTag tag{sample->values[i], {}};
        for (int j = 0; j < 4; ++j)
            tag.corners[j] = {sample->values[i+1+2*j], sample->values[i+2+2*j]};
        result.push_back(tag);
    }
    return result;
}

inline std::optional<AprilTag> largest_april_tag(const Sample* sample, int wanted_id = -1) {
    std::optional<AprilTag> best;
    int best_area = 0;
    for (const auto& tag : april_tags(sample)) {
        if (wanted_id >= 0 && tag.id != wanted_id) continue;
        int twice_area = 0;
        for (int i = 0; i < 4; ++i) {
            const auto& a = tag.corners[i];
            const auto& b = tag.corners[(i+1)%4];
            twice_area += a[0]*b[1] - a[1]*b[0];
        }
        if (std::abs(twice_area) > best_area) {
            best = tag;
            best_area = std::abs(twice_area);
        }
    }
    return best;
}

struct Observation {
    int now_ms = 0;
    std::unordered_map<std::string, std::vector<Sample>> sensors;

    const Sample* latest(const std::string& id) const {
        const auto entry = sensors.find(id);
        return entry == sensors.end() || entry->second.empty() ? nullptr : &entry->second.back();
    }

    Bytes uart_received(const std::string& camera) const {
        const Sample* row = latest("uart/" + camera);
        return row ? Bytes(row->values.begin(), row->values.end()) : Bytes{};
    }
};

struct Action {
    double left = 0, right = 0;
    double lift = 0;  // Retained for source compatibility with older bots.
    std::vector<UartWrite> uart;
};

template<class Bot>
int run(Bot& bot) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Config config;
    std::string command, line;
    if (!std::getline(std::cin, line)) return 1;
    std::istringstream init(line);
    if (!(init >> command >> config.team >> config.assist >> config.shovel >> config.started_ms)
        || command != "INIT")
        return 1;
    if (init >> config.chassis) {
        int count;
        if (!(init >> config.motor >> config.battery >> config.inward_m >> config.lateral_m >> count)
            || count < 0 || count > max_sensors)
            return 1;
        config.sensor_ids.resize(count);
        for (auto& id : config.sensor_ids)
            if (!(init >> id)) return 1;
        if (init >> command) return 1;
    }
    bot.init(config);
    std::cout << "READY\n" << std::flush;
    int rows;
    Observation observation;
    while (std::cin >> command >> observation.now_ms >> rows) {
        if (command != "STEP" || rows < 0 || rows > max_sensor_rows) return 2;
        observation.sensors.clear();
        for (int row = 0; row < rows; ++row) {
            std::string id;
            Sample sample;
            int count;
            if (!(std::cin >> id >> sample.at_ms >> count) || count < 0 || count > 500) return 3;
            sample.values.resize(count);
            for (int& value : sample.values)
                if (!(std::cin >> value)) return 4;
            if (id != "match/status") observation.sensors[id].push_back(std::move(sample));
        }
        const Action action = bot.step(observation);
        std::cout << "ACTION " << action.left << ' ' << action.right << " 0";
        detail::write_uart(std::cout, action.uart);
        std::cout << '\n' << std::flush;
    }
    return 0;
}
}
