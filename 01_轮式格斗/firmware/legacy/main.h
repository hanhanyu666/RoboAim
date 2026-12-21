#pragma once

#include <math.h>
#include <stdint.h>

typedef struct { int unused; } UART_HandleTypeDef;
typedef struct { int Instance; } TIM_HandleTypeDef;
typedef struct { int index; } ADC_HandleTypeDef;

enum { GPIOC, GPIOD };
enum { GPIO_PIN_0, GPIO_PIN_1, GPIO_PIN_3, GPIO_PIN_15 };
enum { TIM6 = 6, TIM7 = 7 };
enum { TIM_CHANNEL_1, TIM_CHANNEL_2, TIM_CHANNEL_3, TIM_CHANNEL_4 };
enum { HAL_OK, ADC_CALIB_OFFSET_LINEARITY, ADC_SINGLE_ENDED };

uint32_t HAL_GetTick(void);
void HAL_Delay(uint32_t duration);
int HAL_GPIO_ReadPin(int port, int pin);
void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *timer);
void arena_pwm(int channel, int duty);
void Error_Handler(void);
uint32_t HAL_ADC_GetValue(ADC_HandleTypeDef *adc);

#define HAL_TIM_Base_Start_IT(timer) ((void)(timer))
#define HAL_TIM_PWM_Start(timer, channel) ((void)(timer), (void)(channel))
#define __HAL_TIM_SetCompare(timer, channel, duty) ((void)(timer), arena_pwm((channel), (duty)))
#define HAL_ADCEx_Calibration_Start(adc, mode, ended) ((void)(adc), (void)(mode), (void)(ended), HAL_OK)
#define HAL_ADC_Start(adc) ((void)(adc))
#define HAL_ADC_PollForConversion(adc, timeout) ((void)(adc), (void)(timeout))
#define HAL_ADC_Stop(adc) ((void)(adc))
