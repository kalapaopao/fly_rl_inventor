#include "inner_loop_ctrl.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

static inline float clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

void InnerLoop_Init(InnerLoopCtrl_t *ctrl) {
    memset(ctrl, 0, sizeof(*ctrl));
    ctrl->q[0] = 1.0f; /* Identity quaternion */
    ctrl->g_body[0] = 0.0f;
    ctrl->g_body[1] = -1.0f; /* Level upright: gravity points along -Y in base_link (+Y up) */
    ctrl->g_body[2] = 0.0f;

    ctrl->angle_limit_deg = 60.0f; /* Matches v4-Max training limit (60 deg); clamp lower only if linkage mechanically hits stop */
    ctrl->pwm_center_us   = 1500.0f;
    ctrl->pwm_us_per_deg  = 11.111111f; /* 500 us / 45 deg; calibrate on your PTK 7350MG-D linkage! */
    for (int i = 0; i < 4; ++i) {
        ctrl->fin_trim_deg[i] = 0.0f;
        ctrl->fin_sign[i]     = 1.0f;
    }
}

void InnerLoop_ResetFlight(InnerLoopCtrl_t *ctrl) {
    memset(ctrl->obs_hist, 0, sizeof(ctrl->obs_hist));
    memset(ctrl->prev_act, 0, sizeof(ctrl->prev_act));
    ctrl->obs_initialized     = 0;
    ctrl->rail_launch_started = 0;
    ctrl->v_launch_est        = 0.0f;
    ctrl->drag_decel_ema      = 0.0f;
}

/* Lightweight Mahony-style 6-axis attitude & gravity estimator in base_link (+X right, +Y up, -Z nose).
 * During free flight, accelerometer correction gain kp is kept very low (0.05) because aerodynamic
 * lift/drag maneuvers produce real specific force that must NOT corrupt the gravity estimate.
 */
void InnerLoop_UpdateIMU200Hz(
    InnerLoopCtrl_t *ctrl,
    const float gyro_rad_s[3],
    const float accel_m_s2[3],
    float dt_s,
    uint8_t on_rail)
{
    float gx = gyro_rad_s[0];
    float gy = gyro_rad_s[1];
    float gz = gyro_rad_s[2];

    float qw = ctrl->q[0], qx = ctrl->q[1], qy = ctrl->q[2], qz = ctrl->q[3];

    /* Predicted unit "up" vector (world +Y = [0, 1, 0]) rotated into body frame:
     * R_bw^T * [0, 1, 0]^T = second row of R_bw = [2*(qx*qy + qw*qz), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qw*qx)]
     */
    float up_x = 2.0f * (qx * qy + qw * qz);
    float up_y = 1.0f - 2.0f * (qx * qx + qz * qz);
    float up_z = 2.0f * (qy * qz - qw * qx);

    /* Accelerometer correction only when |accel| is near 1g (stationary/gentle glide) */
    float anorm = sqrtf(accel_m_s2[0] * accel_m_s2[0]
                      + accel_m_s2[1] * accel_m_s2[1]
                      + accel_m_s2[2] * accel_m_s2[2]);
    if (anorm > 6.5f && anorm < 13.5f) {
        float inv_a = 1.0f / anorm;
        float ax = accel_m_s2[0] * inv_a;
        float ay = accel_m_s2[1] * inv_a;
        float az = accel_m_s2[2] * inv_a;

        /* Cross product: measured_up x estimated_up */
        float ex = ay * up_z - az * up_y;
        float ey = az * up_x - ax * up_z;
        float ez = ax * up_y - ay * up_x;

        float kp = on_rail ? 2.0f : 0.05f;
        gx += kp * ex;
        gy += kp * ey;
        gz += kp * ez;
    }

    /* Quaternion first-order integration: q_dot = 0.5 * q * [0, gx, gy, gz] */
    float half_dt = 0.5f * dt_s;
    float dqw = (-qx * gx - qy * gy - qz * gz) * half_dt;
    float dqx = ( qw * gx + qy * gz - qz * gy) * half_dt;
    float dqy = ( qw * gy - qx * gz + qz * gx) * half_dt;
    float dqz = ( qw * gz + qx * gy - qy * gx) * half_dt;

    qw += dqw; qx += dqx; qy += dqy; qz += dqz;
    float qnorm = sqrtf(qw * qw + qx * qx + qy * qy + qz * qz);
    if (qnorm > 1e-6f) {
        float inv_q = 1.0f / qnorm;
        qw *= inv_q; qx *= inv_q; qy *= inv_q; qz *= inv_q;
    }
    ctrl->q[0] = qw; ctrl->q[1] = qx; ctrl->q[2] = qy; ctrl->q[3] = qz;

    /* Unit gravity vector in body frame = -up_body (world gravity is -Y) */
    ctrl->g_body[0] = -2.0f * (qx * qy + qw * qz);
    ctrl->g_body[1] = -(1.0f - 2.0f * (qx * qx + qz * qz));
    ctrl->g_body[2] = -2.0f * (qy * qz - qw * qx);

    /* Euler angles for telemetry logging (deg) */
    float rad2deg = 180.0f / (float)M_PI;
    ctrl->euler_deg[0] = atan2f(-ctrl->g_body[0], -ctrl->g_body[1]) * rad2deg; /* roll */
    ctrl->euler_deg[1] = asinf(clampf(-ctrl->g_body[2], -1.0f, 1.0f)) * rad2deg; /* pitch */
    ctrl->euler_deg[2] = atan2f(2.0f * (qw * qy + qx * qz),
                                1.0f - 2.0f * (qx * qx + qy * qy)) * rad2deg;   /* yaw */

    /* Environment & launch estimators (matches outer_loop_env.py) */
    if (on_rail) {
        /* Forward acceleration is along -Z, so forward specific force is -accel_z.
         * Gate launch start at 35 m/s^2 so sitting idle on 33-deg rail (-az ~ 5.34 m/s^2)
         * never drifts v_launch_est or pollutes the 6-frame RL history with static 1g. */
        float fwd_acc = -accel_m_s2[2];
        if (fwd_acc >= 35.0f) {
            ctrl->rail_launch_started = 1;
        }
        if (ctrl->rail_launch_started && fwd_acc > 1.5f) {
            ctrl->v_launch_est += fwd_acc * dt_s;
        }
    } else {
        ctrl->rail_launch_started = 1;
        /* Free-flight axial drag deceleration (+Z specific force) EMA */
        float alpha = clampf(dt_s / 0.12f, 0.0f, 1.0f);
        ctrl->drag_decel_ema += alpha * (accel_m_s2[2] - ctrl->drag_decel_ema);
    }
}

void InnerLoop_MixToFinsDeg(const float act[4], float angle_limit_deg, float fin_deg[4]) {
    float a0 = clampf(act[0], -1.0f, 1.0f);
    float a1 = clampf(act[1], -1.0f, 1.0f);
    float a2 = clampf(act[2], -1.0f, 1.0f);
    float a3 = clampf(act[3], -1.0f, 1.0f);

    float p = 0.75f * a0;
    float y = 0.75f * a1;
    float py_l1 = fabsf(p) + fabsf(y);
    if (py_l1 > 0.85f) {
        float sc = 0.85f / py_l1;
        p *= sc;
        y *= sc;
    }
    float r = 0.18f * a2;
    float w = 0.06f * a3;

    fin_deg[0] = clampf( p - y + r + w, -1.0f, 1.0f) * angle_limit_deg;
    fin_deg[1] = clampf(-p - y + r - w, -1.0f, 1.0f) * angle_limit_deg;
    fin_deg[2] = clampf(-p + y + r + w, -1.0f, 1.0f) * angle_limit_deg;
    fin_deg[3] = clampf( p + y + r - w, -1.0f, 1.0f) * angle_limit_deg;
}

static void _push_obs_frame(
    InnerLoopCtrl_t *ctrl,
    const float gyro_rad_s[3],
    const float accel_m_s2[3],
    float ax_cmd_m_s2,
    float ay_cmd_m_s2)
{
    float f[INNER_OBS_FRAME_DIM];
    f[0]  = clampf(gyro_rad_s[0]  / 5.0f,  -5.0f, 5.0f);
    f[1]  = clampf(gyro_rad_s[1]  / 5.0f,  -5.0f, 5.0f);
    f[2]  = clampf(gyro_rad_s[2]  / 5.0f,  -5.0f, 5.0f);
    f[3]  = clampf(accel_m_s2[0]  / 10.0f, -5.0f, 5.0f);
    f[4]  = clampf(accel_m_s2[1]  / 10.0f, -5.0f, 5.0f);
    f[5]  = clampf(accel_m_s2[2]  / 10.0f, -5.0f, 5.0f);
    f[6]  = ctrl->g_body[0];
    f[7]  = ctrl->g_body[1];
    f[8]  = ctrl->g_body[2];
    f[9]  = ctrl->prev_act[0];
    f[10] = ctrl->prev_act[1];
    f[11] = ctrl->prev_act[2];
    f[12] = ctrl->prev_act[3];
    f[13] = clampf(ax_cmd_m_s2 / INNER_CMD_ACCEL_MAX, -1.5f, 1.5f);
    f[14] = clampf(ay_cmd_m_s2 / INNER_CMD_ACCEL_MAX, -1.5f, 1.5f);

    if (!ctrl->obs_initialized) {
        for (int s = 0; s < INNER_OBS_STACK; ++s) {
            memcpy(ctrl->obs_hist[s], f, sizeof(f));
        }
        ctrl->obs_initialized = 1;
    } else {
        memmove(ctrl->obs_hist[0], ctrl->obs_hist[1],
                (INNER_OBS_STACK - 1) * INNER_OBS_FRAME_DIM * sizeof(float));
        memcpy(ctrl->obs_hist[INNER_OBS_STACK - 1], f, sizeof(f));
    }
}

void InnerLoop_Step50Hz(
    InnerLoopCtrl_t *ctrl,
    const float gyro_rad_s[3],
    const float accel_m_s2[3],
    float ax_cmd_m_s2,
    float ay_cmd_m_s2,
    uint8_t on_rail,
    float out_act[4],
    float out_fin_deg[4],
    uint16_t out_pwm_us[4])
{
    float eff_accel[3] = { accel_m_s2[0], accel_m_s2[1], accel_m_s2[2] };
    if (on_rail) {
        if (-accel_m_s2[2] >= 35.0f) {
            ctrl->rail_launch_started = 1;
        }
        if (!ctrl->rail_launch_started) {
            /* Keep 6-frame inner history aligned with GPU t=0 zero-accel baseline while idle on rail */
            eff_accel[0] = 0.0f;
            eff_accel[1] = 0.0f;
            eff_accel[2] = 0.0f;
            ctrl->obs_initialized = 0;
        }
    } else {
        ctrl->rail_launch_started = 1;
    }

    _push_obs_frame(ctrl, gyro_rad_s, eff_accel, ax_cmd_m_s2, ay_cmd_m_s2);

    if (on_rail) {
        /* Lock fins at aerodynamic neutral while on launch rail */
        for (int i = 0; i < 4; ++i) {
            out_act[i] = 0.0f;
            ctrl->prev_act[i] = 0.0f;
            out_fin_deg[i] = 0.0f;
            float pwm = ctrl->pwm_center_us + ctrl->fin_sign[i] * ctrl->fin_trim_deg[i] * ctrl->pwm_us_per_deg;
            out_pwm_us[i] = (uint16_t)clampf(pwm, 900.0f, 2100.0f);
        }
        return;
    }

    /* 1. RunningMeanStd normalization */
    float x[INNER_ACTOR_DIM];
    const float *flat = &ctrl->obs_hist[0][0];
    for (int i = 0; i < INNER_ACTOR_DIM; ++i) {
        x[i] = clampf((flat[i] - INNER_ACTOR_MEAN[i]) * INNER_ACTOR_INV_STD[i], -10.0f, 10.0f);
    }

    /* 2. FC1 (90 -> 128) + Tanh */
    float h1[INNER_HIDDEN_DIM];
    for (int i = 0; i < INNER_HIDDEN_DIM; ++i) {
#if INNER_WEIGHTS_INT8
        float acc = 0.0f;
        const int8_t *w = INNER_FC1_W_Q[i];
        for (int j = 0; j < INNER_ACTOR_DIM; ++j) {
            acc += (float)w[j] * x[j];
        }
        h1[i] = tanhf(acc * INNER_FC1_S[i] + INNER_FC1_B[i]);
#else
        float acc = INNER_FC1_B[i];
        const float *w = INNER_FC1_W[i];
        for (int j = 0; j < INNER_ACTOR_DIM; ++j) {
            acc += w[j] * x[j];
        }
        h1[i] = tanhf(acc);
#endif
    }

    /* 3. FC2 (128 -> 128) + Tanh */
    float h2[INNER_HIDDEN_DIM];
    for (int i = 0; i < INNER_HIDDEN_DIM; ++i) {
#if INNER_WEIGHTS_INT8
        float acc = 0.0f;
        const int8_t *w = INNER_FC2_W_Q[i];
        for (int j = 0; j < INNER_HIDDEN_DIM; ++j) {
            acc += (float)w[j] * h1[j];
        }
        h2[i] = tanhf(acc * INNER_FC2_S[i] + INNER_FC2_B[i]);
#else
        float acc = INNER_FC2_B[i];
        const float *w = INNER_FC2_W[i];
        for (int j = 0; j < INNER_HIDDEN_DIM; ++j) {
            acc += w[j] * h1[j];
        }
        h2[i] = tanhf(acc);
#endif
    }

    /* 4. Action Head (128 -> 4) + Clamp [-1, 1] */
    for (int i = 0; i < INNER_ACTION_DIM; ++i) {
#if INNER_WEIGHTS_INT8
        float acc = 0.0f;
        const int8_t *w = INNER_ACT_W_Q[i];
        for (int j = 0; j < INNER_HIDDEN_DIM; ++j) {
            acc += (float)w[j] * h2[j];
        }
        out_act[i] = clampf(acc * INNER_ACT_S[i] + INNER_ACT_B[i], -1.0f, 1.0f);
#else
        float acc = INNER_ACT_B[i];
        const float *w = INNER_ACT_W[i];
        for (int j = 0; j < INNER_HIDDEN_DIM; ++j) {
            acc += w[j] * h2[j];
        }
        out_act[i] = clampf(acc, -1.0f, 1.0f);
#endif
        ctrl->prev_act[i] = out_act[i];
    }

    /* 5. X-tail v2 anti-saturation mixer + mechanical trim -> PWM (us) */
    InnerLoop_MixToFinsDeg(out_act, ctrl->angle_limit_deg, out_fin_deg);
    for (int i = 0; i < 4; ++i) {
        float total_deg = out_fin_deg[i] + ctrl->fin_trim_deg[i];
        float pwm = ctrl->pwm_center_us + ctrl->fin_sign[i] * total_deg * ctrl->pwm_us_per_deg;
        out_pwm_us[i] = (uint16_t)clampf(pwm, 900.0f, 2100.0f);
    }
}

void InnerLoop_GetStepTestCmd(float flight_time_s, float *ax_cmd_out, float *ay_cmd_out) {
    /* Safe Sim2Real flight identification sequence (total ~1.6 s):
     *   0.00 ~ 0.35 s : (0, 0)     -> Ballistic straight hold (check trim & drag)
     *   0.35 ~ 0.75 s : (0, +2.5)  -> Gentle pull-up lift step (check pitch/lift authority)
     *   0.75 ~ 1.15 s : (+2.5, 0)  -> Gentle lateral turn step (check yaw/lateral authority & roll coupling)
     *   > 1.15 s      : (0, 0)     -> Return to straight glide
     */
    if (flight_time_s < 0.35f) {
        *ax_cmd_out = 0.0f;
        *ay_cmd_out = 0.0f;
    } else if (flight_time_s < 0.75f) {
        *ax_cmd_out = 0.0f;
        *ay_cmd_out = 2.5f;
    } else if (flight_time_s < 1.15f) {
        *ax_cmd_out = 2.5f;
        *ay_cmd_out = 0.0f;
    } else {
        *ax_cmd_out = 0.0f;
        *ay_cmd_out = 0.0f;
    }
}
