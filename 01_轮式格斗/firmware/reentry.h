#ifndef ARENA_REENTRY_H
#define ARENA_REENTRY_H

uint8_t Arena_DeckSupported(void);
uint8_t Arena_OnClimbSlope(void);
uint8_t Arena_AtClimbLip(void);
void Arena_StageConfirmReentry(void);
void Arena_StartReentryFinish(void);
void Arena_StartOpeningTurn(void);

static uint8_t Arena_ReentryProbesOnSurface(void)
{
    return HAL_GPIO_ReadPin(LEFT_LIGHT_GPIO_Port, LEFT_LIGHT_Pin) == GPIO_PIN_SET &&
           HAL_GPIO_ReadPin(RIGHT_LIGHT_GPIO_Port, RIGHT_LIGHT_Pin) == GPIO_PIN_SET;
}

static uint8_t Arena_SeesStage(void)
{
    return Arena_OnClimbSlope() == 0U && g_stage_debug_info.model_feature_valid != 0U &&
           g_stage_debug_info.judged_type == STAGE_ON_STAGE &&
           Arena_ReentryProbesOnSurface() != 0U;
}

static uint8_t Arena_ReenteredStage(void)
{
    return Arena_ReentryProbesOnSurface() != 0U &&
           ((g_stage_type == STAGE_ON_STAGE && Arena_SeesStage() != 0U) ||
            Arena_DeckSupported() != 0U);
}

static uint8_t Arena_WaitForOpeningDeck(uint32_t duration_ms)
{
    while (duration_ms != 0U && Arena_DeckSupported() == 0U)
    {
        uint32_t interval = duration_ms < 20U ? duration_ms : 20U;
        osDelay(interval);
        duration_ms -= interval;
    }
    return Arena_DeckSupported();
}

static uint8_t Arena_ReentryDelay(uint32_t duration_ms)
{
    if (state_manager.current_state != STATE_REENTER_STAGE)
    {
        osDelay(duration_ms);
        return 0U;
    }

    while (duration_ms != 0U && Arena_ReenteredStage() == 0U)
    {
        uint32_t interval = duration_ms < 20U ? duration_ms : 20U;
        osDelay(interval);
        duration_ms -= interval;
    }
    return Arena_ReenteredStage();
}

static uint8_t Arena_ReentryNeedsReverse(void)
{
    if (Arena_ReenteredStage() != 0U)
    {
        return 0U;
    }
    Run_Forward(190);
    if (Arena_ReentryDelay(800U) != 0U)
    {
        return 0U;
    }
    // Wait for the classification window to catch up if the newest valid
    // model result and both near probes already agree on the deck.
    while (Arena_ReenteredStage() == 0U && Arena_SeesStage() != 0U)
    {
        Motor_StopAll();
        osDelay(20U);
    }
    return Arena_ReenteredStage() == 0U;
}

#if defined(ARENA_REENTRY_RETRY)
static uint8_t Arena_RetryReverseClimb(void)
{
    // Release the lip while the car is still pitched over it. More reverse
    // torque here just spins wheels that have lost support.
    Run_Forward(380);
    uint32_t elapsed = 0U;
    while (Arena_OnClimbSlope() != 0U && elapsed < 400U)
    {
        if (Arena_ReentryDelay(20U) != 0U) { return 1U; }
        elapsed += 20U;
    }
    if (Arena_OnClimbSlope() != 0U) { return 0U; }
    if (Arena_ReentryDelay(120U) != 0U) { return 1U; }
    Run_Back(-100);
    if (Arena_ReentryDelay(100U) != 0U) { return 1U; }
    Run_Back(-250);
    if (Arena_ReentryDelay(60U) != 0U) { return 1U; }
    Run_Back(-520);
    return Arena_ReentryDelay(950U);
}
#endif

static void Arena_FinishReverseClimb(void)
{
    if (Arena_AtClimbLip() != 0U)
    {
        Run_Back(-520);
        if (Arena_ReentryDelay(300U) != 0U) { return; }
    }
#if defined(ARENA_REENTRY_RETRY)
    if (Arena_OnClimbSlope() != 0U && Arena_RetryReverseClimb() != 0U) { return; }
#endif

    Run_Back(-220);
    if (Arena_ReentryDelay(140U) != 0U) { return; }

    Motor_StopAll();
    (void)Arena_ReentryDelay(100U);
}

#endif
