#include "bot.hpp"
#include <algorithm>
#include <iterator>

struct Controller {
    std::string camera;
    arena::Bytes received;
    int visible_tags = -1;
    int last_request = -200;

    void init(const arena::Config& config) {
        for (const auto& sensor : config.sensor_ids) {
            if (sensor.rfind("camera/", 0) == 0) {
                camera = sensor;
                break;
            }
        }
    }

    arena::Action step(const arena::Observation& input) {
        auto bytes = input.uart_received(camera);
        received.insert(received.end(), bytes.begin(), bytes.end());
        auto tag = std::find(received.begin(), received.end(), 0xa5);
        while (std::distance(tag, received.end()) >= 3) {
            if ((tag[0] ^ tag[1]) == tag[2]) {
                visible_tags = tag[1];
                tag = std::find(tag + 3, received.end(), 0xa5);
            } else {
                tag = std::find(tag + 1, received.end(), 0xa5);
            }
        }
        received.erase(received.begin(), tag);

        arena::Action command;
        if (visible_tags >= 0) {
            command.left = command.right = visible_tags ? -.18 : -.12;
        }
        if (!camera.empty() && input.now_ms - last_request >= 200) {
            last_request = input.now_ms;
            command.uart.push_back({camera, {0x52}});
        }
        return command;
    }
};

int main() {
    Controller controller;
    return arena::run(controller);
}
