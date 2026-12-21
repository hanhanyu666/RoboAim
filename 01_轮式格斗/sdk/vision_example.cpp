#include "vision.hpp"

struct Vision {
    std::string camera;
    bool requested = false;

    void init(const arena::VisionConfig& config) {
        camera = config.cameras.front();
    }

    std::vector<arena::UartWrite> step(const arena::VisionObservation& input) {
        for (auto byte : input.uart_received(camera)) {
            if (byte == 0x52) requested = true;
        }
        const auto* image = input.frame(camera);
        if (!requested || !image) return {};
        requested = false;

        // Reply with the number of visible printed tags in this exposure.
        const auto count = static_cast<std::uint8_t>(image->tags.size());
        return {{camera, {0xa5, count, static_cast<std::uint8_t>(0xa5 ^ count)}}};
    }
};

int main() {
    Vision vision;
    return arena::run_vision(vision);
}
