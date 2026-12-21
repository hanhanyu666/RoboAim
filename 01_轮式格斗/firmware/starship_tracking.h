#ifndef ARENA_STARSHIP_TRACKING_H
#define ARENA_STARSHIP_TRACKING_H

#include "Track_Enemy.h"

#define ARENA_REJECT_FRIENDLY_BLOCK 7U

uint8_t Arena_ConfirmTrackTarget(EnemyInfo *candidate);
uint8_t Arena_ConfirmCloseFrontTarget(EnemyInfo *candidate);
uint8_t Arena_IsFriendlyBlockSegment(float bearing_deg, uint16_t range_mm, uint16_t width_mm);
int16_t Arena_TrackAngle(void);
uint8_t Arena_TrackHeadingSettled(void);

#endif
