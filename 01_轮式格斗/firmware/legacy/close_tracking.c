#include "close_tracking.h"

#include "main.h"
#include "main_task.h"
#include "MotorDriver.h"
#include "Task_ADC.h"
#include "Task_Gpio.h"

extern int gpio_signal;
extern int camera_sign_new;
extern int pvp_error;
extern uint32_t distance_3;

enum {
    FRONT_LOW = 0, RIGHT_LOW = 2, REAR_LOW = 4, REAR_HIGH = 5, LEFT_LOW = 6,
    LEFT_REAR_DIAGONAL = 8, RIGHT_REAR_DIAGONAL = 9,
    LEFT_FRONT_DIAGONAL = 10, RIGHT_FRONT_DIAGONAL = 11
};

static int max_adc(int a, int b)
{
    return ADC1_Values[a] > ADC1_Values[b] ? ADC1_Values[a] : ADC1_Values[b];
}

static int probes_over_deck(void)
{
    return now_stage == 1 && pvp_error == 0 && gpio_signal == 0
           && gpio_data[2] == 0 && gpio_data[3] == 0;
}

static int shovel_edge_detected(void)
{
    // The front pins go high when the shovel probes lose the deck.
    return HAL_GPIO_ReadPin(GPIOC, GPIO_PIN_0) != 0 || HAL_GPIO_ReadPin(GPIOC, GPIO_PIN_1) != 0;
}

void Legacy_ForwardUntilShovelEdge(uint32_t duration_ms)
{
    if (!shovel_edge_detected()) {
        const uint32_t started = HAL_GetTick();
        run_Forword(19);
        while (HAL_GetTick() - started < duration_ms && !shovel_edge_detected()) {
            HAL_Delay(1);
        }
    }
    stop();
}

void Legacy_RecoverMixedEdge(void)
{
    const int front_left = gpio_data[2] != 0;
    const int front_right = gpio_data[3] != 0;
    if (front_left != front_right) {
        // Turn the nose away from the unsupported front corner. Recheck the
        // probes on the next tick so the rear-edge escape can take over.
        const int turn = front_right ? 28 : -28;
        around_speed(turn, -turn);
    } else if (gpio_signal != 3) {
        // Both front probes lost support, with a rear probe still on the deck.
        back(-28);
    } else {
        stop();
    }
}

static void avoid_own_block(int retreat_ms)
{
    int elapsed;
    for (elapsed = 0; elapsed < retreat_ms && probes_over_deck(); elapsed += 5) {
        back(-LEGACY_RETREAT_PWM);
        HAL_Delay(5);
    }
    for (elapsed = 0; elapsed < LEGACY_PIVOT_MS && probes_over_deck(); elapsed += 5) {
        Turn_left(-LEGACY_PIVOT_PWM, LEGACY_PIVOT_PWM);
        HAL_Delay(5);
    }
    stop();
    camera_sign_new = -1;
}

void Legacy_TrackOnStage(void)
{
    const int front = ADC1_Values[FRONT_LOW];
    const int near_edge = gpio_data[4] != 0;
    LegacyTracking command = Legacy_TrackingCommand(
        front, ADC1_Values[LEFT_FRONT_DIAGONAL], ADC1_Values[RIGHT_FRONT_DIAGONAL],
        max_adc(LEFT_LOW, LEFT_REAR_DIAGONAL), max_adc(RIGHT_LOW, RIGHT_REAR_DIAGONAL),
        max_adc(REAR_LOW, REAR_HIGH), distance_3 < 100, near_edge, camp == camera_sign_new);
    if (command.target == LEGACY_DIAGONAL || command.target == LEGACY_SIDE) {
        const int pivot = near_edge ? 29 : command.target == LEGACY_DIAGONAL ? 52 : 60;
        command.turn = command.turn > 0 ? pivot : -pivot;
    } else if (command.target == LEGACY_FRONT && !near_edge) {
        command.turn = 7 * command.turn / 4;
    }
    if (command.target == LEGACY_OWN_BLOCK) {
        avoid_own_block(Legacy_RetreatDuration(front));
    } else if (command.turn != 0) {
        around_speed(command.speed + command.turn, command.speed - command.turn);
    } else if (command.speed < 0) {
        back(command.speed);
    } else {
        run_Forword(command.speed);
    }
}
