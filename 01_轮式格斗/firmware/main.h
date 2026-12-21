#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct { int unused; } UART_HandleTypeDef;
typedef enum { HAL_OK = 0, HAL_ERROR = 1, HAL_BUSY = 2, HAL_TIMEOUT = 3 } HAL_StatusTypeDef;
typedef enum { GPIO_PIN_RESET = 0, GPIO_PIN_SET = 1 } GPIO_PinState;
#define LEFT_LIGHT_GPIO_Port 0
#define RIGHT_LIGHT_GPIO_Port 0
#define LEFT_LIGHT_2_GPIO_Port 0
#define RIGHT_LIGHT_2_GPIO_Port 0
#define LEFT_LIGHT_Pin 1
#define RIGHT_LIGHT_Pin 2
#define LEFT_LIGHT_2_Pin 3
#define RIGHT_LIGHT_2_Pin 4
#ifdef __cplusplus
extern "C" {
#endif
uint32_t HAL_GetTick(void);
GPIO_PinState HAL_GPIO_ReadPin(int port, int pin);
#ifdef __cplusplus
}
#endif
