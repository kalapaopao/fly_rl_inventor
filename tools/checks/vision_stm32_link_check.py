"""End-to-end verification of STM32 330Hz 4-fin controller, X-tail mixer, and Nano <-> STM32 UART v2 link."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import json
from pathlib import Path
import sys
import time
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT))

from stm32_flight_controller import (
    DigitalServoBank330Hz,
    STATE_GLIDE_HOLD,
    STATE_VISION_GUIDED,
    Stm32FlightController,
    x_tail_mix,
)
from uart_v2_frames import encode_target
from vision_mcu_link import SimulatedUartChannel


def check_330hz_servos():
    cfg = dict(angle_limit_deg=25.0, servo_rate_deg_s=150.0, servo_lag_ms=30.0)
    bank = DigitalServoBank330Hz(cfg)
    bank.set_command_deg([40.0, -15.0, 10.0, 0.0])  # channel 0 exceeds 25 deg limit -> clamped
    hist = []
    for step in range(1000):  # 1.0 s at 1 ms
        t = step * 0.001
        hist.append(bank.step(t, 0.001))
    hist = np.array(hist)
    assert 328 <= bank.pwm_updates <= 332, f"expected ~330 PWM updates/s, got {bank.pwm_updates}"
    # Slew + lag means at 50 ms channel 0 cannot jump instantaneously to 25 deg
    assert 1.0 < hist[50, 0] < 10.0, hist[50]
    # By 1.0 s it settles accurately to clamped [25, -15, 10, 0]
    np.testing.assert_allclose(hist[-1], [25.0, -15.0, 10.0, 0.0], atol=0.05)
    return dict(pwm_updates_1s=bank.pwm_updates, settled_deg=np.round(hist[-1], 3).tolist())


def check_x_mixer_and_nullspace():
    p_up = x_tail_mix(10.0, 0.0, 0.0, limit_deg=18.0)
    y_lt = x_tail_mix(0.0, 10.0, 0.0, limit_deg=18.0)
    r_ccw = x_tail_mix(0.0, 0.0, 10.0, limit_deg=18.0)
    np.testing.assert_allclose(p_up, [10.0, -10.0, -10.0, 10.0], atol=1e-9)
    np.testing.assert_allclose(y_lt, [-10.0, -10.0, 10.0, 10.0], atol=1e-9)
    np.testing.assert_allclose(r_ccw, [-10.0, -10.0, -10.0, -10.0], atol=1e-9)
    # Combined large command: nullspace centering + desaturation keeps all 4 channels within +/-15 deg
    comb = x_tail_mix(12.0, 8.0, 5.0, limit_deg=15.0)
    assert np.max(np.abs(comb)) <= 15.0 + 1e-9, comb
    return dict(pitch_up=p_up.tolist(), yaw_left=y_lt.tolist(), roll_ccw=r_ccw.tolist(), combined_clamped=np.round(comb, 3).tolist())


def check_uart_faults_and_watchdog():
    link_cfg = dict(
        angle_limit_deg=25.0, servo_rate_deg_s=180.0, servo_lag_ms=30.0,
        link_delay_ms=5.0, link_jitter_ms=1.5, drop_probability=0.10,
        corrupt_probability=0.10, watchdog_ms=120.0,
    )
    ch = SimulatedUartChannel(link_cfg, seed=7, extra_processing_delay_ms=12.0)
    mcu = Stm32FlightController(link_cfg, mode="guided")
    guided_seen = False
    for step in range(800):  # 0.8 s
        t = step * 0.001
        # Send 50 Hz CMD 0x01 for first 0.5 s, then silence link to trigger watchdog!
        if step < 500 and step % 20 == 0:
            seq = (step // 20 + 1) % 256
            ch.send(encode_target(seq, True, 5.0, -3.0, 0.0, 0.0, 18.0), t)
        rx = ch.receive(t)
        if rx:
            mcu.feed_uart_bytes(rx, t)
        if step % 5 == 0:
            mcu.update_control(t, np.zeros(3))
        mcu.step_servos(t, 0.001)
        if mcu.state == STATE_VISION_GUIDED:
            guided_seen = True
    assert guided_seen, "STM32 never entered VISION_GUIDED"
    assert mcu.state == STATE_GLIDE_HOLD, f"expected GLIDE_HOLD after watchdog silence, got {mcu.state}"
    assert mcu.watchdog_trips >= 1, mcu.stats()
    assert ch.dropped_frames >= 1 or ch.corrupted_frames >= 1, ch.stats()
    assert 13.0 <= ch.stats()["mean_latency_ms"] <= 22.0, ch.stats()
    return dict(channel=ch.stats(), mcu=mcu.stats())


def main():
    out = _PROJECT_ROOT / "runs" / time.strftime("vision_stm32_link_check_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    res_servo = check_330hz_servos()
    res_mix = check_x_mixer_and_nullspace()
    res_uart = check_uart_faults_and_watchdog()

    # End-to-end free-flight trials: sweep (4-fin motion) + guided (Nano Vision -> UART v2 -> STM32 -> 4 fins)
    from ship_launch_trial import run_once
    rc_sweep = run_once(["--seed", "42", "--seconds", "1.8", "--ctrl-mode", "sweep"])
    assert rc_sweep == 0
    rc_guided = run_once(["--seed", "42", "--seconds", "1.0", "--ctrl-mode", "guided"])
    assert rc_guided == 0

    report = dict(
        status="PASSED",
        servo_330hz=res_servo,
        x_mixer=res_mix,
        uart_faults_and_watchdog=res_uart,
        free_flight_sweep_rc=rc_sweep,
        free_flight_guided_rc=rc_guided,
    )
    (out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
