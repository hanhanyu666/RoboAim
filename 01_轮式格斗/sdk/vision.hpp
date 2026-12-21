#pragma once
#include "bot.hpp"

namespace arena {
struct VisionConfig {
    std::string team;
    std::vector<std::string> cameras;
};

struct CameraFrame {
    int at_ms = 0;
    std::vector<AprilTag> tags;
};

struct VisionObservation {
    int now_ms = 0;
    std::unordered_map<std::string, Bytes> uart;
    std::unordered_map<std::string, CameraFrame> frames;

    const CameraFrame* frame(const std::string& camera) const {
        const auto entry = frames.find(camera);
        return entry == frames.end() ? nullptr : &entry->second;
    }

    const Bytes& uart_received(const std::string& camera) const {
        static const Bytes empty;
        const auto entry = uart.find(camera);
        return entry == uart.end() ? empty : entry->second;
    }
};

template<class Vision>
int run_vision(Vision& vision) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string command;
    VisionConfig config;
    int count;
    if (!(std::cin >> command >> config.team >> count) || command != "VISION_INIT" ||
        count < 1 || count > max_sensors) return 1;
    config.cameras.resize(count);
    for (auto& camera : config.cameras) if (!(std::cin >> camera)) return 1;
    vision.init(config);
    std::cout << "READY\n" << std::flush;

    VisionObservation observation;
    int uart_rows, frame_rows;
    while (std::cin >> command >> observation.now_ms >> uart_rows >> frame_rows) {
        if (command != "VISION_STEP" || uart_rows < 0 || uart_rows > count ||
            frame_rows < 0 || frame_rows > count) return 2;
        observation.uart.clear();
        observation.frames.clear();
        for (int i = 0; i < uart_rows; ++i) {
            std::string camera, encoded;
            if (!(std::cin >> camera >> encoded) || !detail::decode_uart(encoded, observation.uart[camera]))
                return 3;
        }
        for (int i = 0; i < frame_rows; ++i) {
            std::string camera;
            CameraFrame frame;
            int tags;
            if (!(std::cin >> camera >> frame.at_ms >> tags) || tags < 0 || tags > 18) return 4;
            frame.tags.resize(tags);
            for (auto& detection : frame.tags) {
                if (!(std::cin >> detection.id)) return 5;
                for (auto& corner : detection.corners)
                    if (!(std::cin >> corner[0] >> corner[1])) return 5;
            }
            observation.frames.emplace(camera, std::move(frame));
        }
        std::cout << "VISION";
        detail::write_uart(std::cout, vision.step(observation));
        std::cout << '\n' << std::flush;
    }
    return 0;
}
}  // namespace arena
