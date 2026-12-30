#!/bin/sh
# Unified GC4653 80fps + RL Vision + Gap-Free Triggered Flight Recorder supervisor
set -eu
ROOT="$(cd "$(dirname "$0")" && pwd)"
BASE_CONFIG="${FLY_CONFIG_FILE:-$ROOT/config.yaml}"
BOOT_CONFIG="$ROOT/config_boot.yaml"
CONFIG="$BASE_CONFIG"

config_error() { echo "CONFIG_ERROR: $*" >&2; exit 2; }
validate_integer() {
    key=$1; value=$2; low=$3; high=$4
    case "$value" in ''|*[!0-9]*) config_error "$key must be an integer ($low..$high)";; esac
    [ "$value" -ge "$low" ] && [ "$value" -le "$high" ] || config_error "$key outside $low..$high"
}
validate_float() {
    key=$1; value=$2
    case "$value" in '' ) config_error "$key must be a number";; -*) rest=${value#-};; *) rest=$value;; esac
    case "$rest" in ''|.|*[!0-9.]*|*.*.*) config_error "$key must be a number (got '$value')";; esac
}

EXPOSURE_MODE=manual
MANUAL_EXP_US=2500
MANUAL_AGAIN=2048
MANUAL_DGAIN=1024
MANUAL_ISPGAIN=1024
AUTO_EXP_MAX_US=0
AUTO_AGAIN_MAX=0
AUTO_DGAIN_MAX=0
AUTO_ISPGAIN_MAX=0
BLC_MODE=manual
BLC_R=256
BLC_GR=256
BLC_GB=256
BLC_B=256
TNR_ENABLE=false
JPEG_QUALITY=75
RECORD_STRIDE=3
WEB_FPS=25
RUN_SECONDS=120
RECORD_ENABLE=false
RECORDING=0
WEB_BIND=auto
DISPLAY_ENABLE=true
OSD_ENABLE=false
DETECT_ENABLE=true
DETECT_STRIDE=1
CROP_WIDTH=1088
FULL_FRAME_STRIDE=4
YUV_Y_MIN=45
YUV_U_MAX=115
YUV_V_MAX=112
YUV_CHROMA_EXCESS_MIN=28
WHITE_CORE_FUSION=true
YOLO_GATE_ENABLE=false
YOLO_MODEL=rm2027_yolo_320_int8.cvimodel
YOLO_ENEMY_COLOR=blue
CAM_FX=755.4
CAM_FY=755.4
CAM_CX=660.3
CAM_CY=372.2
RL_ENABLE=true
RL_MODEL=rm2027_base.rlp
RL_MODEL_OUTPOST=rm2027_outpost.rlp
RL_TARGET_MODE=auto
RL_DEFAULT_TARGET=base
RL_SPEED_THRESH_M_S=16.5
RL_DRAG_THRESH_M_S2=4.10
RL_DRAG_MIN_M_S2=1.20
UART_ENABLE=true
UART_DEVICE=/dev/ttyS1
UART_BAUD=921600
UART_RATE_HZ=100
FLIGHT_LOG_ENABLE=true
TRIGGER_MODE=true
MAX_RECORD_S=30
TRIGGER_COOLDOWN_S=5

load_config_file() {
    cfg_file=$1
    [ -r "$cfg_file" ] || config_error "missing/unreadable $cfg_file"
    while IFS= read -r line || [ -n "$line" ]; do
        line=$(printf '%s' "$line" | tr -d '\r')
        line=${line%%#*}
        case "$line" in *[![:space:]]*) ;; *) continue;; esac
        case "$line" in *:*) ;; *) config_error "expected key: value in $cfg_file";; esac
        key=$(printf '%s' "${line%%:*}" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        value=$(printf '%s' "${line#*:}" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        case "$key" in
            exposure_mode) EXPOSURE_MODE=$value;;
            manual_exposure_us) MANUAL_EXP_US=$value;;
            manual_analog_gain_x1024) MANUAL_AGAIN=$value;;
            manual_digital_gain_x1024) MANUAL_DGAIN=$value;;
            manual_isp_gain_x1024) MANUAL_ISPGAIN=$value;;
            auto_exposure_max_us) AUTO_EXP_MAX_US=$value;;
            auto_analog_gain_max_x1024) AUTO_AGAIN_MAX=$value;;
            auto_digital_gain_max_x1024) AUTO_DGAIN_MAX=$value;;
            auto_isp_gain_max_x1024) AUTO_ISPGAIN_MAX=$value;;
            black_level_mode) BLC_MODE=$value;;
            black_level_r) BLC_R=$value;;
            black_level_gr) BLC_GR=$value;;
            black_level_gb) BLC_GB=$value;;
            black_level_b) BLC_B=$value;;
            tnr_enable) TNR_ENABLE=$value;;
            jpeg_quality) JPEG_QUALITY=$value;;
            record_stride) RECORD_STRIDE=$value;;
            web_fps) WEB_FPS=$value;;
            run_seconds) RUN_SECONDS=$value;;
            record_enable) RECORD_ENABLE=$value;;
            web_ip) WEB_BIND=$value;;
            display_enable) DISPLAY_ENABLE=$value;;
            osd_enable) OSD_ENABLE=$value;;
            detect_enable) DETECT_ENABLE=$value;;
            detect_stride) DETECT_STRIDE=$value;;
            crop_width) CROP_WIDTH=$value;;
            full_frame_stride) FULL_FRAME_STRIDE=$value;;
            yuv_y_min) YUV_Y_MIN=$value;;
            yuv_u_max) YUV_U_MAX=$value;;
            yuv_v_max) YUV_V_MAX=$value;;
            yuv_chroma_excess_min) YUV_CHROMA_EXCESS_MIN=$value;;
            white_core_fusion) WHITE_CORE_FUSION=$value;;
            yolo_gate_enable) YOLO_GATE_ENABLE=$value;;
            yolo_model) YOLO_MODEL=$value;;
            yolo_enemy_color) YOLO_ENEMY_COLOR=$value;;
            cam_fx) CAM_FX=$value;;
            cam_fy) CAM_FY=$value;;
            cam_cx) CAM_CX=$value;;
            cam_cy) CAM_CY=$value;;
            rl_enable) RL_ENABLE=$value;;
            rl_model|rl_model_base) RL_MODEL=$value;;
            rl_model_outpost) RL_MODEL_OUTPOST=$value;;
            rl_target_mode) RL_TARGET_MODE=$value;;
            rl_default_target) RL_DEFAULT_TARGET=$value;;
            rl_speed_thresh_m_s) RL_SPEED_THRESH_M_S=$value;;
            rl_drag_thresh_m_s2) RL_DRAG_THRESH_M_S2=$value;;
            rl_drag_min_m_s2) RL_DRAG_MIN_M_S2=$value;;
            uart_enable) UART_ENABLE=$value;;
            uart_device) UART_DEVICE=$value;;
            uart_baud) UART_BAUD=$value;;
            uart_rate_hz) UART_RATE_HZ=$value;;
            flight_log_enable) FLIGHT_LOG_ENABLE=$value;;
            trigger_mode) TRIGGER_MODE=$value;;
            max_record_s) MAX_RECORD_S=$value;;
            trigger_cooldown_s) TRIGGER_COOLDOWN_S=$value;;
            *) config_error "unknown key $key in $cfg_file";;
        esac
    done < "$cfg_file"
}

load_config_file "$BASE_CONFIG"
if [ "${AUTO_BOOT:-0}" = "1" ] && [ -r "$BOOT_CONFIG" ]; then
    load_config_file "$BOOT_CONFIG"
    CONFIG="$BASE_CONFIG+$BOOT_CONFIG"
fi

[ -n "${UART_DEVICE_OVERRIDE:-}" ] && UART_DEVICE="$UART_DEVICE_OVERRIDE"
[ -n "${MAX_RECORD_S_OVERRIDE:-}" ] && MAX_RECORD_S="$MAX_RECORD_S_OVERRIDE"
[ -n "${TRIGGER_COOLDOWN_S_OVERRIDE:-}" ] && TRIGGER_COOLDOWN_S="$TRIGGER_COOLDOWN_S_OVERRIDE"

validate_integer manual_exposure_us "$MANUAL_EXP_US" 100 10000
validate_integer jpeg_quality "$JPEG_QUALITY" 50 95
validate_integer record_stride "$RECORD_STRIDE" 1 10
validate_integer web_fps "$WEB_FPS" 5 60
validate_integer detect_stride "$DETECT_STRIDE" 1 10
validate_integer crop_width "$CROP_WIDTH" 64 1280
validate_integer full_frame_stride "$FULL_FRAME_STRIDE" 1 8
validate_integer max_record_s "$MAX_RECORD_S" 3 600
validate_integer trigger_cooldown_s "$TRIGGER_COOLDOWN_S" 0 3600
validate_integer run_seconds "$RUN_SECONDS" 0 86400
validate_float cam_fx "$CAM_FX"
validate_float cam_fy "$CAM_FY"
validate_float cam_cx "$CAM_CX"
validate_float cam_cy "$CAM_CY"
validate_float rl_speed_thresh_m_s "$RL_SPEED_THRESH_M_S"
validate_float rl_drag_thresh_m_s2 "$RL_DRAG_THRESH_M_S2"
validate_float rl_drag_min_m_s2 "$RL_DRAG_MIN_M_S2"
case "$RL_TARGET_MODE" in auto|base|outpost) ;; *) config_error "rl_target_mode must be auto|base|outpost (got '$RL_TARGET_MODE')";; esac
case "$RL_DEFAULT_TARGET" in base|outpost) ;; *) config_error "rl_default_target must be base|outpost (got '$RL_DEFAULT_TARGET')";; esac

case "$RL_MODEL" in
    /*) RL_MODEL_PATH="$RL_MODEL";;
    *)  RL_MODEL_PATH="$ROOT/$RL_MODEL";;
esac
case "$RL_MODEL_OUTPOST" in
    '') RL_OUTPOST_MODEL_PATH='';;
    /*) RL_OUTPOST_MODEL_PATH="$RL_MODEL_OUTPOST";;
    *)  RL_OUTPOST_MODEL_PATH="$ROOT/$RL_MODEL_OUTPOST";;
esac

DURATION=${1:-$RUN_SECONDS}
if [ "$DURATION" = '--check-config' ]; then
    echo "CONFIG_OK config=$CONFIG exp=$EXPOSURE_MODE:${MANUAL_EXP_US}us q=$JPEG_QUALITY rec_stride=$RECORD_STRIDE display=$DISPLAY_ENABLE osd=$OSD_ENABLE record=$RECORD_ENABLE trigger=$TRIGGER_MODE(max=${MAX_RECORD_S}s,cd=${TRIGGER_COOLDOWN_S}s) detect=$DETECT_ENABLE rl=$RL_ENABLE(mode=$RL_TARGET_MODE,base=$RL_MODEL_PATH,outpost=$RL_OUTPOST_MODEL_PATH,drag_thr=$RL_DRAG_THRESH_M_S2,spd_thr=$RL_SPEED_THRESH_M_S) uart=$UART_ENABLE($UART_DEVICE@$UART_BAUD)"
    exit 0
fi
if [ "$DURATION" = '--recording' ] || [ "$DURATION" = '--recoding' ]; then
    RECORDING=1
    DURATION=${2:-$RUN_SECONDS}
fi
if [ "$RECORD_ENABLE" = 'true' ]; then
    RECORDING=1
fi
validate_integer duration "$DURATION" 0 86400

export RECORD80_EXPOSURE_MODE="$EXPOSURE_MODE"
export RECORD80_MANUAL_EXP_US="$MANUAL_EXP_US"
export RECORD80_MANUAL_AGAIN="$MANUAL_AGAIN"
export RECORD80_MANUAL_DGAIN="$MANUAL_DGAIN"
export RECORD80_MANUAL_ISPGAIN="$MANUAL_ISPGAIN"
export RECORD80_AUTO_EXP_MAX_US="$AUTO_EXP_MAX_US"
export RECORD80_AUTO_AGAIN_MAX="$AUTO_AGAIN_MAX"
export RECORD80_AUTO_DGAIN_MAX="$AUTO_DGAIN_MAX"
export RECORD80_AUTO_ISPGAIN_MAX="$AUTO_ISPGAIN_MAX"
export RECORD80_BLC_MODE="$BLC_MODE"
export RECORD80_BLC_R="$BLC_R"
export RECORD80_BLC_GR="$BLC_GR"
export RECORD80_BLC_GB="$BLC_GB"
export RECORD80_BLC_B="$BLC_B"
export TNR_ENABLE="$TNR_ENABLE"
export RECORD80_JPEG_QUALITY="$JPEG_QUALITY"
export RECORD_STRIDE="$RECORD_STRIDE"
export WEB_FPS="$WEB_FPS"
export DISPLAY_ENABLE="$DISPLAY_ENABLE"
export OSD_ENABLE="$OSD_ENABLE"
export DETECT_ENABLE="$DETECT_ENABLE"
export DETECT_STRIDE="$DETECT_STRIDE"
export CROP_WIDTH="$CROP_WIDTH"
export FULL_FRAME_STRIDE="$FULL_FRAME_STRIDE"
export YUV_Y_MIN="$YUV_Y_MIN"
export YUV_U_MAX="$YUV_U_MAX"
export YUV_V_MAX="$YUV_V_MAX"
export YUV_CHROMA_EXCESS_MIN="$YUV_CHROMA_EXCESS_MIN"
export WHITE_CORE_FUSION="$WHITE_CORE_FUSION"
export YOLO_GATE_ENABLE="$YOLO_GATE_ENABLE"
export YOLO_MODEL_PATH="$YOLO_MODEL"
export YOLO_ENEMY_COLOR="$YOLO_ENEMY_COLOR"
export CAM_FX="$CAM_FX"
export CAM_FY="$CAM_FY"
export CAM_CX="$CAM_CX"
export CAM_CY="$CAM_CY"
export RL_ENABLE="$RL_ENABLE"
export RL_MODEL_PATH="$RL_MODEL_PATH"
export RL_OUTPOST_MODEL_PATH="$RL_OUTPOST_MODEL_PATH"
export RL_TARGET_MODE="$RL_TARGET_MODE"
export RL_DEFAULT_TARGET="$RL_DEFAULT_TARGET"
export RL_SPEED_THRESH_M_S="$RL_SPEED_THRESH_M_S"
export RL_DRAG_THRESH_M_S2="$RL_DRAG_THRESH_M_S2"
export RL_DRAG_MIN_M_S2="$RL_DRAG_MIN_M_S2"
export UART_ENABLE="$UART_ENABLE"
export UART_DEVICE="$UART_DEVICE"
export UART_BAUD="$UART_BAUD"
export UART_RATE_HZ="$UART_RATE_HZ"
export FLIGHT_LOG_ENABLE="$FLIGHT_LOG_ENABLE"
export FLIGHT_LOG_ROOT="${FLIGHT_LOG_ROOT_OVERRIDE:-$ROOT/flight_logs}"
export TRIGGER_MODE="$TRIGGER_MODE"
export MAX_RECORD_S="$MAX_RECORD_S"
export TRIGGER_COOLDOWN_S="$TRIGGER_COOLDOWN_S"

REG=0x030028c4
ORIG=0x00200001
TARGET=0x00210001
LOCK="$ROOT/.camera.lock"
LOG=/tmp/rl_vision_camera.log
CAM_PID=''
OWN_LOCK=0
CHANGED=0
clock() { devmem "$REG" 32; }

finish() {
    code=$?
    trap - EXIT INT TERM HUP
    if [ -n "$CAM_PID" ]; then
        kill -TERM "$CAM_PID" 2>/dev/null || :
        wait "$CAM_PID" 2>/dev/null || :
    fi
    if [ "$CHANGED" -eq 1 ]; then
        current=$(clock || echo ERROR)
        if [ "$current" = "$TARGET" ]; then
            devmem "$REG" 32 "$ORIG" || echo CLOCK_RESTORE_FAILED
        fi
    fi
    if [ "$OWN_LOCK" -eq 1 ] && [ -d "$LOCK" ]; then
        rm -f "$LOCK/supervisor.pid" "$LOCK/camera.pid"
        rmdir "$LOCK" 2>/dev/null || :
    fi
    [ "$OWN_LOCK" -eq 1 ] && echo "FINAL_CLOCK=$(clock) LOG=$LOG"
    exit "$code"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

[ -x "$ROOT/camera" ] || { echo "Missing $ROOT/camera"; exit 3; }
case "$(uname -r)" in 5.10.4-tag*) ;; *) echo "WRONG_KERNEL=$(uname -r)"; exit 3;; esac
if [ -e "$LOCK" ]; then
    sh "$ROOT/stop.sh" --recover || { echo "CAMERA_IN_USE; run: sh $ROOT/stop.sh"; exit 3; }
fi
if pidof camera >/dev/null 2>&1; then
    echo "CAMERA_IN_USE; run: sh $ROOT/stop.sh"; exit 3
fi

TEMP_MAX_START=80000
TEMP_MAX_RUN=85000
if [ "${AUTO_BOOT:-0}" = "1" ]; then
    TEMP_MAX_START=90000
    TEMP_MAX_RUN=95000
fi
TEMP=$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 45000)
[ "$TEMP" -lt "$TEMP_MAX_START" ] || { echo "TOO_HOT_TO_START=$TEMP"; exit 4; }
[ "$(clock)" = "$ORIG" ] || devmem "$REG" 32 "$ORIG"

# Ensure LicheeRV Nano GPIOA_19 (UART1_TX) and GPIOA_18 (UART1_RX) are muxed to UART1 (0x6)
if [ "$UART_ENABLE" = "true" ] && [ "$UART_DEVICE" = "/dev/ttyS1" ]; then
    devmem 0x03001064 32 0x6 || :
    devmem 0x03001068 32 0x6 || :
fi

mkdir "$LOCK"
OWN_LOCK=1
printf '%s\n' "$$" > "$LOCK/supervisor.pid"
export LD_LIBRARY_PATH=/mnt/system/usr/lib:/mnt/system/usr/lib/3rd:/usr/bin/lib
export WEB_IP_BIND="$WEB_BIND"
WEB_IP=0.0.0.0

: > "$LOG"
if [ "$RECORDING" -eq 1 ]; then
    RECORD_DIR="$ROOT/recordings"
    mkdir -p "$RECORD_DIR"
    "$ROOT/camera" "$WEB_IP" "$RECORD_DIR" 80 --recording-internal >>"$LOG" 2>&1 &
else
    "$ROOT/camera" "$WEB_IP" /tmp 80 >>"$LOG" 2>&1 &
fi
CAM_PID=$!
printf '%s\n' "$CAM_PID" > "$LOCK/camera.pid"

# Wait up to 9s for CAMERA_READY before switching GC4653 MCLK to 36MHz (80fps)
READY_OK=0
i=0
while [ "$i" -lt 18 ]; do
    sleep 0.5 2>/dev/null || sleep 1
    kill -0 "$CAM_PID" 2>/dev/null || { echo CAMERA_EXITED_EARLY; tail -25 "$LOG"; exit 5; }
    if grep -q '^CAMERA_READY' "$LOG" 2>/dev/null; then
        READY_OK=1
        break
    fi
    i=$((i + 1))
done
[ "$READY_OK" -eq 1 ] || { echo CAMERA_NOT_READY; tail -25 "$LOG"; exit 5; }

# Boost sensor clock to 36MHz AFTER camera + VI + VENC are initialized (~80fps)
CHANGED=1
devmem "$REG" 32 "$TARGET"
echo "CAMERA_RUNNING config=$CONFIG fps_target=80 rec_stride=$RECORD_STRIDE jpeg_q=$JPEG_QUALITY exp=${MANUAL_EXP_US}us display=$DISPLAY_ENABLE trigger=$TRIGGER_MODE recording=$RECORDING rl=$RL_ENABLE duration=${DURATION}s"
[ "$DISPLAY_ENABLE" = "true" ] && echo "WEB_READY http://<board-ip>:8081/  (snapshot: /snapshot.jpg)"
[ "$RECORDING" -eq 1 ] && echo "RECORDING_DIR=$ROOT/recordings"

START=$(date +%s)
LAST_STATS=''
LOOP_TICK=0
while [ "$DURATION" -eq 0 ] || [ $(( $(date +%s) - START )) -lt "$DURATION" ]; do
    sleep 2
    kill -0 "$CAM_PID" 2>/dev/null || { echo CAMERA_CRASH; tail -25 "$LOG"; exit 6; }
    TEMP=$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 45000)
    [ "$TEMP" -lt "$TEMP_MAX_RUN" ] || { echo "TEMP_LIMIT=$TEMP"; exit 7; }
    NEW_STATS=$(grep '^capture_frames=' "$LOG" | tail -n 1 || :)
    if [ -n "$NEW_STATS" ] && [ "$NEW_STATS" != "$LAST_STATS" ]; then
        echo "$NEW_STATS"
        LAST_STATS="$NEW_STATS"
    fi
    # Cap /tmp tmpfs log size at ~512KB during 24/7 operation so RAM tmpfs never fills up
    LOOP_TICK=$((LOOP_TICK + 1))
    if [ $((LOOP_TICK % 60)) -eq 0 ] && [ -f "$LOG" ]; then
        LOG_SZ=$(wc -c < "$LOG" 2>/dev/null || echo 0)
        if [ "$LOG_SZ" -gt 524288 ]; then
            tail -n 200 "$LOG" > "$LOG.tmp" 2>/dev/null && cat "$LOG.tmp" > "$LOG" && rm -f "$LOG.tmp" || :
        fi
    fi
done
echo TEST_COMPLETED
