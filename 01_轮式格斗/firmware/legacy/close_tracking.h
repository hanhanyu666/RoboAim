#pragma once

#include <stdint.h>

enum LegacyTarget {
    LEGACY_PATROL, LEGACY_FRONT, LEGACY_DIAGONAL, LEGACY_SIDE, LEGACY_REAR, LEGACY_OWN_BLOCK
};

typedef struct {
    enum LegacyTarget target;
    int speed;
    int turn;
} LegacyTracking;

enum {
    LEGACY_FRONT_ADC = 23000, LEGACY_DIAGONAL_ADC = 22000, LEGACY_SIDE_ADC = 21500,
    LEGACY_REAR_ADC = 25000, LEGACY_CLOSE_ADC = 32000,
    LEGACY_PIVOT_MS = 450, LEGACY_PIVOT_PWM = 35, LEGACY_RETREAT_PWM = 25
};

static inline int Legacy_AimDirection(int left, int right, int threshold)
{
    if (left > threshold && left - right > 1500) return 1;
    if (right > threshold && right - left > 1500) return -1;
    return 0;
}

static inline LegacyTracking Legacy_TrackingCommand(int front, int left_front, int right_front,
                                                     int left, int right, int rear, int blocked_at_rear,
                                                     int dark_floor, int own_block_ahead)
{
    LegacyTracking command = {LEGACY_PATROL, dark_floor ? 14 : 35, 0};
    const int diagonal = Legacy_AimDirection(left_front, right_front, LEGACY_DIAGONAL_ADC);
    if (front > LEGACY_FRONT_ADC) {
        if (own_block_ahead) {
            command.target = LEGACY_OWN_BLOCK;
            command.speed = -LEGACY_RETREAT_PWM;
            return command;
        }
        command.target = LEGACY_FRONT;
        command.speed = dark_floor ? 38 : front > LEGACY_CLOSE_ADC ? 80 : 65;
        const int strongest_diagonal = left_front > right_front ? left_front : right_front;
        if (diagonal != 0 && strongest_diagonal > front + 750) {
            const int scaled = diagonal * (left_front - right_front) / 500;
            command.turn = diagonal * (scaled > 10 ? 10 : scaled);
        }
    } else {
        const int side = Legacy_AimDirection(left, right, LEGACY_SIDE_ADC);
        if (diagonal != 0 || side != 0) {
            command.target = diagonal != 0 ? LEGACY_DIAGONAL : LEGACY_SIDE;
            command.speed = 0;
            command.turn = (diagonal != 0 ? diagonal : side) * (dark_floor ? 22 : diagonal != 0 ? 31 : 37);
        } else if (rear > LEGACY_REAR_ADC || blocked_at_rear) {
            command.target = LEGACY_REAR;
            command.speed = -45;
        }
    }
    return command;
}

static inline int Legacy_RetreatDuration(int front)
{
    return front > LEGACY_CLOSE_ADC ? 350 : 320;
}

void Legacy_TrackOnStage(void);
void Legacy_RecoverMixedEdge(void);
void Legacy_ForwardUntilShovelEdge(uint32_t duration_ms);
