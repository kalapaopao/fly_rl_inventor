/* STM32 Stage-1 RL Inner-Loop Overload Controller + Air/Gravity Estimator
 *
 * Coordinate Frame (base_link, MUST match simulation):
 *   +X : Right wing
 *   +Y : Up
 *   -Z : Nose forward (+Z points to tail)
 *
 * Servo Channel Order (X-tail, viewed from tail looking toward nose):
 *   ch0 : link_001 (bottom-right)
 *   ch1 : link_003 (bottom-left)
 *   ch2 : link_004 (top-left)
 *   ch3 : link_005 (top-right)
 */
#ifndef STM32_INNER_LOOP_CTRL_H
#define STM32_INNER_LOOP_CTRL_H

#include <stdint.h>
#include "inner_loop_weights.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    FLIGHT_STATE_IDLE        = 0,  /* Ground idle / pre-launch (fins centered) */
    FLIGHT_STATE_RAIL        = 1,  /* On launch rail (fins locked at 0 deg, integrating launch velocity) */
    FLIGHT_STATE_STEP_TEST   = 2,  /* Pre-programmed step-response test for Sim2Real calibration */
    FLIGHT_STATE_GLIDE_HOLD  = 3,  /* Closed-loop zero-overload hold (ax_cmd=0, ay_cmd=0) */
    FLIGHT_STATE_GUIDED      = 4,  /* Closed-loop tracking Nano (ax_cmd, ay_cmd) */
} FlightState_t;

typedef struct {
    /* Quaternion q_bw (body -> world, w,x,y,z) for gravity vector & attitude estimation */
    float q[4];
    float g_body[3];        /* Estimated unit gravity vector in body frame */
    float euler_deg[3];     /* [roll, pitch, yaw] in degrees */

    /* Environment / aerodynamics estimators (identical to outer_loop_env.py) */
    float v_launch_est;     /* Estimated launch speed from axial accel integral during rail phase (m/s) */
    float drag_decel_ema;   /* Free-flight axial deceleration EMA (m/s^2, senses air density/drag/wind) */

    /* RL policy sliding window & last action */
    float obs_hist[INNER_OBS_STACK][INNER_OBS_FRAME_DIM];
    float prev_act[INNER_ACTION_DIM];
    uint8_t obs_initialized;
    uint8_t rail_launch_started; /* 0 while sitting idle on rail (holds zero-accel t=0 history), 1 once catapult -az>=35 m/s^2 */

    /* Mechanical zero-lift (flow_aligned) trim per servo (deg) & limit (deg) */
    float fin_trim_deg[4];
    float angle_limit_deg;
    float pwm_center_us;    /* Typically 1500.0f */
    float pwm_us_per_deg;   /* e.g. 500.0f / 45.0f = 11.111f us/deg, calibrate on bench! */
    float fin_sign[4];      /* +1.0f or -1.0f to match physical servo mounting polarity */
} InnerLoopCtrl_t;

/* Initialize controller with default mechanical parameters */
void InnerLoop_Init(InnerLoopCtrl_t *ctrl);

/* Reset RL sliding window & airspeed/drag estimators (call on launch/state reset) */
void InnerLoop_ResetFlight(InnerLoopCtrl_t *ctrl);

/* 200 Hz IMU update: updates quaternion, g_body[3], euler_deg[3], v_launch_est, drag_decel_ema.
 *   gyro_rad_s : body-frame angular rate [gx, gy, gz] (rad/s)
 *   accel_m_s2 : body-frame specific force [ax, ay, az] (m/s^2, stationary level -> ay ≈ +9.81)
 *   dt_s       : sample period (e.g. 0.005f for 200 Hz)
 *   on_rail    : 1 while on launch rail / pre-launch, 0 in free flight
 */
void InnerLoop_UpdateIMU200Hz(
    InnerLoopCtrl_t *ctrl,
    const float gyro_rad_s[3],
    const float accel_m_s2[3],
    float dt_s,
    uint8_t on_rail);

/* v2 high-agility anti-saturation X-tail mixer (matches gpu_dart_env.py::decoupled_action_to_fins_t) */
void InnerLoop_MixToFinsDeg(const float act[4], float angle_limit_deg, float fin_deg[4]);

/* 50 Hz RL inference + mixer + PWM conversion.
 * Outputs:
 *   out_act[4]     : raw RL action in [-1, 1]
 *   out_fin_deg[4] : aerodynamic fin deflection relative to flow_aligned neutral (deg)
 *   out_pwm_us[4]  : final PWM pulse widths (us) ready for 330 Hz timer CCR
 */
void InnerLoop_Step50Hz(
    InnerLoopCtrl_t *ctrl,
    const float gyro_rad_s[3],
    const float accel_m_s2[3],
    float ax_cmd_m_s2,
    float ay_cmd_m_s2,
    uint8_t on_rail,
    float out_act[4],
    float out_fin_deg[4],
    uint16_t out_pwm_us[4]);

/* Optional: built-in Sim2Real step-test command generator (0~0.4s hold, 0.4~0.8s +Y, 0.8~1.2s +X, >1.2s hold) */
void InnerLoop_GetStepTestCmd(float flight_time_s, float *ax_cmd_out, float *ay_cmd_out);

#ifdef __cplusplus
}
#endif

#endif /* STM32_INNER_LOOP_CTRL_H */
