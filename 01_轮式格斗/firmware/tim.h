#pragma once
#define TIM_CHANNEL_1 0
#define TIM_CHANNEL_2 1
#define TIM_CHANNEL_3 2
#define TIM_CHANNEL_4 3
extern int htim1;
void arena_pwm(int channel, int value);
#define HAL_TIM_PWM_Start(timer, channel) ((void)(timer), (void)(channel))
#define __HAL_TIM_SetCompare(timer, channel, value) ((void)(timer), arena_pwm((channel), (value)))
