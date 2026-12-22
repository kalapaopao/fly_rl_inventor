// Unified LicheeRV Nano (SG2002) 80fps GC4653 Camera + RL Vision + RL Policy + UART v2.
// Built directly on the verified 79.95fps VI + threaded hardware VENC + HTTP :8081 + MJPEG AVI
// architecture of licheeRV-nano-greenTarget, upgraded with:
//   - rl_vision::RlVisionFrontend (NV12 zero-copy traditional green beacon + 2D Kalman + v3 features)
//   - Reserved rl_vision::YoloGate hook (yolo_gate_enable in config.yaml, default false)
//   - rl_vision::RlPolicyRunner (50Hz Stage 1+2 Hierarchical RL policy, best_hier_v3.rlp)
//   - rl_vision::UartV2Serial (/dev/ttyS1 bidirectional CMD 0x01/0x02/0x03/0x04)
//   - Clean osd_enable switch in config.yaml (false = zero boxes burned into dataset recordings)

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <mutex>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "avi_mjpeg.h"
#include "rl_vision/rl_policy_runner.hpp"
#include "rl_vision/rl_vision_frontend.hpp"
#include "rl_vision/uart_v2_codec.hpp"
#include "uart_serial_posix.hpp"

extern "C" {
#include "sample_comm.h"
#include <cvi_sys.h>
#include "cvi_venc.h"
#include "cvi_isp.h"
#include "cvi_ae.h"
}

namespace {

// Cached virtual-address table for fixed VI VB pool physical addresses
struct VaCache { CVI_U64 phy; unsigned len; unsigned char* va; };
VaCache g_va[16];
int g_va_n = 0;
unsigned long g_map_miss = 0;

unsigned char* map_cached(CVI_U64 phy, unsigned len) {
    for (int i = 0; i < g_va_n; ++i) {
        if (g_va[i].phy == phy && g_va[i].len == len) return g_va[i].va;
    }
    unsigned char* v = static_cast<unsigned char*>(CVI_SYS_MmapCache(phy, len));
    if (v && g_va_n < 16) {
        g_va[g_va_n++] = VaCache{phy, len, v};
    }
    ++g_map_miss;
    return v;
}

bool env_u32(const char* name, unsigned fallback, unsigned low, unsigned high, unsigned& out) {
    const char* s = getenv(name);
    if (!s) { out = fallback; return true; }
    if (!*s) return false;
    errno = 0; char* end = nullptr;
    unsigned long v = strtoul(s, &end, 10);
    if (errno || *end || v < low || v > high) return false;
    out = static_cast<unsigned>(v);
    return true;
}

bool env_f32(const char* name, float fallback, float low, float high, float& out) {
    const char* s = getenv(name);
    if (!s) { out = fallback; return true; }
    if (!*s) return false;
    errno = 0; char* end = nullptr;
    double v = strtod(s, &end);
    if (errno || *end || v < low || v > high) return false;
    out = static_cast<float>(v);
    return true;
}

bool env_flag(const char* name, bool fallback, bool& out) {
    const char* s = getenv(name);
    if (!s) { out = fallback; return true; }
    if (!*s) return false;
    if (!strcmp(s, "1") || !strcasecmp(s, "true") || !strcasecmp(s, "on") || !strcasecmp(s, "yes")) { out = true; return true; }
    if (!strcmp(s, "0") || !strcasecmp(s, "false") || !strcasecmp(s, "off") || !strcasecmp(s, "no")) { out = false; return true; }
    return false;
}

std::atomic<int> running(1);
std::mutex jpeg_mutex;
std::vector<unsigned char> latest;
unsigned long generation = 0;

std::mutex input_mutex;
VIDEO_FRAME_INFO_S pending{};
bool has_pending = false;

std::atomic<unsigned long> encoded(0), errors(0);
std::atomic<unsigned long> network_sent(0), network_bytes(0), preview_replaced(0);
bool recording_enabled = false;
bool g_display_on = true;
bool g_osd_on = false;
bool g_detect_on = true;
bool g_rl_on = true;
bool g_yolo_gate_on = false;
bool g_tnr_on = false;
unsigned g_web_fps = 30;
unsigned g_detect_stride = 1;
unsigned g_crop_width = 1088;
std::string recording_dir;
std::atomic<int> recording_failed(0);
std::mutex avi_mutex;
std::atomic<bool> avi_active(false);
AviMjpegWriter avi;

void stop_sig(int) { running = 0; }
double now_s() { timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

bool sendall(int fd, const void* ptr, size_t n) {
    const char* p = static_cast<const char*>(ptr);
    while (running && n) {
        ssize_t r = send(fd, p, n, MSG_NOSIGNAL);
        if (r > 0) { p += r; n -= static_cast<size_t>(r); }
        else if (r < 0 && errno == EINTR) continue;
        else return false;
    }
    return !n;
}

void http_client(int fd) {
    timeval timeout{1, 0};
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    int sndbuf = 128 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    char request[2048]{};
    ssize_t n = recv(fd, request, sizeof(request) - 1, 0);
    if (n <= 0) { close(fd); return; }
    const bool snapshot = (strncmp(request, "GET /snapshot.jpg ", 18) == 0 || strncmp(request, "GET /snap.jpg ", 14) == 0);
    const bool stream = (strncmp(request, "GET /live.mjpg ", 15) == 0 || strncmp(request, "GET /stream ", 12) == 0);
    if (!snapshot && !stream) {
        const char page[] = R"PAGE(<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LicheeRV Nano | GC4653 RL Vision</title>
<style>body{margin:0;background:#111923;color:#eef5ff;font:16px sans-serif}main{max-width:1280px;margin:auto;padding:16px}h2{font-size:20px}img{width:100%;height:auto;background:#000}small{color:#aebeca}</style>
<main><h2>GC4653 · 1280 × 720 · 80 FPS (RL Vision)</h2>
<img src="/live.mjpg" alt="摄像头实时画面">
<p><small>参数由 config.yaml 控制（osd_enable / record_enable / rl_enable / yolo_gate_enable）。单帧抓拍：<a href="/snapshot.jpg" style="color:#6cf">/snapshot.jpg</a></small></p></main></html>)PAGE";
        const char header[] = "HTTP/1.0 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";
        sendall(fd, header, sizeof(header) - 1);
        sendall(fd, page, sizeof(page) - 1);
        close(fd);
        return;
    }
    if (stream) {
        const char hdr[] = "HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nCache-Control: no-store, no-cache\r\nPragma: no-cache\r\nConnection: close\r\n\r\n";
        if (!sendall(fd, hdr, sizeof(hdr) - 1)) { close(fd); return; }
    }
    unsigned long seen = 0;
    while (running) {
        std::vector<unsigned char> jpg;
        { std::lock_guard<std::mutex> guard(jpeg_mutex); if (generation != seen) { seen = generation; jpg = latest; } }
        if (jpg.empty()) { usleep(5000); continue; }
        char hdr[256];
        int count = snprintf(hdr, sizeof(hdr), snapshot
            ? "HTTP/1.0 200 OK\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
            : "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n", jpg.size());
        if (count <= 0 || !sendall(fd, hdr, static_cast<size_t>(count)) || !sendall(fd, jpg.data(), jpg.size())) break;
        ++network_sent;
        network_bytes += jpg.size();
        if (snapshot) break;
        if (!sendall(fd, "\r\n", 2)) break;
        const unsigned sleep_us = (g_web_fps > 0) ? (1000000u / g_web_fps) : 33333u;
        usleep(sleep_us); // Configurable web preview FPS; hardware VENC + AVI runs independently at full 80fps
    }
    close(fd);
}

void http_server(int server) {
    struct ClientSlot { std::thread worker; std::atomic<bool> active{false}; };
    ClientSlot slots[4];
    while (running) {
        pollfd p{server, POLLIN, 0};
        if (poll(&p, 1, 100) <= 0) continue;
        int fd = accept(server, nullptr, nullptr);
        if (fd < 0) continue;
        ClientSlot* slot = nullptr;
        for (auto& c : slots) {
            if (!c.active.load()) {
                if (c.worker.joinable()) c.worker.join();
                slot = &c;
                break;
            }
        }
        if (!slot) {
            const char busy[] = "HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            sendall(fd, busy, sizeof(busy) - 1);
            close(fd);
            continue;
        }
        slot->active = true;
        slot->worker = std::thread([fd, slot]() { http_client(fd); slot->active = false; });
    }
    close(server);
    for (auto& s : slots) if (s.worker.joinable()) s.worker.join();
}

void encoder_worker() {
    while (running) {
        VIDEO_FRAME_INFO_S frame{};
        bool got = false;
        { std::lock_guard<std::mutex> guard(input_mutex); if (has_pending) { frame = pending; has_pending = false; got = true; } }
        if (!got) { usleep(1000); continue; }
        VENC_RECV_PIC_PARAM_S receive{};
        receive.s32RecvPicNum = 1;
        int e = CVI_VENC_StartRecvFrame(0, &receive);
        if (!e) e = CVI_VENC_SendFrame(0, &frame, 1000);
        if (!e) {
            VENC_PACK_S packets[64]{};
            VENC_STREAM_S stream{};
            stream.pstPack = packets;
            stream.u32PackCount = 64;
            e = CVI_VENC_GetStream(0, &stream, 1000);
            if (!e) {
                std::vector<unsigned char> jpg;
                for (unsigned i = 0; i < stream.u32PackCount; ++i) {
                    const auto& p = packets[i];
                    if (p.pu8Addr && p.u32Len >= p.u32Offset) {
                        jpg.insert(jpg.end(), p.pu8Addr + p.u32Offset, p.pu8Addr + p.u32Len);
                    }
                }
                CVI_VENC_ReleaseStream(0, &stream);
                if (jpg.size() < 4 || jpg[0] != 0xFF || jpg[1] != 0xD8) {
                    e = -1;
                } else {
                    if (avi_active.load(std::memory_order_relaxed)) {
                        std::lock_guard<std::mutex> lk(avi_mutex);
                        if (avi_active.load(std::memory_order_relaxed) &&
                            !avi.write(recording_dir, jpg.data(), jpg.size(), frame.stVFrame.u64PTS)) {
                            recording_failed = 1;
                            avi_active.store(false, std::memory_order_relaxed);
                        }
                    }
                    { std::lock_guard<std::mutex> guard(jpeg_mutex); latest.swap(jpg); ++generation; }
                    ++encoded;
                }
            }
        }
        CVI_VENC_StopRecvFrame(0);
        CVI_VI_ReleaseChnFrame(0, 0, &frame);
        if (e) { ++errors; fprintf(stderr, "VENC encode rc=0x%x\n", e); if (errors >= 5) running = 0; }
    }
    std::lock_guard<std::mutex> guard(input_mutex);
    if (has_pending) { CVI_VI_ReleaseChnFrame(0, 0, &pending); has_pending = false; }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "Usage: %s <web_ip> <record_dir> <fps_mode> [--recording-internal]\n", argv[0]);
        return 2;
    }
    if (argc == 5) {
        if (strcmp(argv[4], "--recording-internal") != 0) return 2;
        recording_enabled = true;
        recording_dir = argv[2];
    }

    // Parse environment variables populated by start.sh from config.yaml
    unsigned full_frame_stride = 4, yuv_y_min = 45, yuv_u_max = 115, yuv_v_max = 112, yuv_chroma_excess_min = 28;
    bool white_core_fusion = true;
    if (!env_flag("DISPLAY_ENABLE", true, g_display_on) ||
        !env_flag("OSD_ENABLE", false, g_osd_on) ||
        !env_flag("DETECT_ENABLE", true, g_detect_on) ||
        !env_flag("RL_ENABLE", true, g_rl_on) ||
        !env_flag("YOLO_GATE_ENABLE", false, g_yolo_gate_on) ||
        !env_flag("TNR_ENABLE", false, g_tnr_on) ||
        !env_flag("WHITE_CORE_FUSION", true, white_core_fusion) ||
        !env_u32("WEB_FPS", 30, 5, 60, g_web_fps) ||
        !env_u32("DETECT_STRIDE", 1, 1, 10, g_detect_stride) ||
        !env_u32("CROP_WIDTH", 1088, 64, 1280, g_crop_width) ||
        !env_u32("FULL_FRAME_STRIDE", 4, 1, 8, full_frame_stride) ||
        !env_u32("YUV_Y_MIN", 45, 0, 255, yuv_y_min) ||
        !env_u32("YUV_U_MAX", 115, 0, 255, yuv_u_max) ||
        !env_u32("YUV_V_MAX", 112, 0, 255, yuv_v_max) ||
        !env_u32("YUV_CHROMA_EXCESS_MIN", 28, 0, 255, yuv_chroma_excess_min)) {
        fprintf(stderr, "Invalid RL/Vision env parameter\n");
        return 2;
    }

    float cam_fx = 1023.2f, cam_fy = 1022.2f, cam_cx = 643.8f, cam_cy = 382.8f;
    if (!env_f32("CAM_FX", 1023.2f, 100.0f, 10000.0f, cam_fx) ||
        !env_f32("CAM_FY", 1022.2f, 100.0f, 10000.0f, cam_fy) ||
        !env_f32("CAM_CX", 643.8f, 0.0f, 2560.0f, cam_cx) ||
        !env_f32("CAM_CY", 382.8f, 0.0f, 1440.0f, cam_cy)) {
        fprintf(stderr, "Invalid camera intrinsics\n");
        return 2;
    }

    bool uart_enable = true;
    bool flight_log_enable = true;
    bool trigger_mode = true;
    unsigned trigger_cooldown_s = 5;
    unsigned uart_baud = 115200, uart_rate_hz = 50;
    const char* uart_dev = getenv("UART_DEVICE") ? getenv("UART_DEVICE") : "/dev/ttyS1";
    const char* rl_model_path = getenv("RL_MODEL_PATH") ? getenv("RL_MODEL_PATH") : "";
    const char* flight_log_root = getenv("FLIGHT_LOG_ROOT") ? getenv("FLIGHT_LOG_ROOT") : "/root/rl_vision_deploy/flight_logs";
    if (!env_flag("UART_ENABLE", true, uart_enable) ||
        !env_flag("FLIGHT_LOG_ENABLE", true, flight_log_enable) ||
        !env_flag("TRIGGER_MODE", true, trigger_mode) ||
        !env_u32("TRIGGER_COOLDOWN_S", 5, 0, 3600, trigger_cooldown_s) ||
        !env_u32("UART_BAUD", 115200, 9600, 4000000, uart_baud) ||
        !env_u32("UART_RATE_HZ", 50, 1, 200, uart_rate_hz)) {
        fprintf(stderr, "Invalid UART env parameter\n");
        return 2;
    }
    // Manual --recording CLI flag overrides trigger standby so manual dataset capture still works immediately
    if (recording_enabled) {
        trigger_mode = false;
        avi_active.store(true, std::memory_order_relaxed);
    }

    const char* exposure_mode = getenv("RECORD80_EXPOSURE_MODE") ? getenv("RECORD80_EXPOSURE_MODE") : "manual";
    const char* blc_mode = getenv("RECORD80_BLC_MODE") ? getenv("RECORD80_BLC_MODE") : "manual";
    unsigned blc_r, blc_gr, blc_gb, blc_b;
    unsigned quality, auto_exp, auto_again, auto_dgain, auto_ispgain;
    unsigned manual_exp, manual_again, manual_dgain, manual_ispgain;
    if (!env_u32("RECORD80_BLC_R", 256, 0, 4095, blc_r) ||
        !env_u32("RECORD80_BLC_GR", 256, 0, 4095, blc_gr) ||
        !env_u32("RECORD80_BLC_GB", 256, 0, 4095, blc_gb) ||
        !env_u32("RECORD80_BLC_B", 256, 0, 4095, blc_b) ||
        !env_u32("RECORD80_JPEG_QUALITY", 90, 75, 95, quality) ||
        !env_u32("RECORD80_AUTO_EXP_MAX_US", 0, 0, 10000, auto_exp) ||
        !env_u32("RECORD80_AUTO_AGAIN_MAX", 0, 0, 16384, auto_again) ||
        !env_u32("RECORD80_AUTO_DGAIN_MAX", 0, 0, 4096, auto_dgain) ||
        !env_u32("RECORD80_AUTO_ISPGAIN_MAX", 0, 0, 4096, auto_ispgain) ||
        !env_u32("RECORD80_MANUAL_EXP_US", 3000, 100, 10000, manual_exp) ||
        !env_u32("RECORD80_MANUAL_AGAIN", 1024, 1024, 16384, manual_again) ||
        !env_u32("RECORD80_MANUAL_DGAIN", 1024, 1024, 4096, manual_dgain) ||
        !env_u32("RECORD80_MANUAL_ISPGAIN", 1024, 1024, 4096, manual_ispgain)) {
        fprintf(stderr, "Invalid RECORD80 tuning value\n");
        return 2;
    }

    setvbuf(stdout, nullptr, _IOLBF, 0);
    signal(SIGPIPE, SIG_IGN);

    // 1. Load RL Policy if enabled
    rl_vision::RlPolicyRunner policy;
    if (g_rl_on) {
        std::string err;
        if (!rl_model_path || !*rl_model_path || !policy.load(rl_model_path, &err)) {
            fprintf(stderr, "RL_POLICY_LOAD_FAILED: %s\n", err.c_str());
            return 3;
        }
        const auto& pm = policy.meta();
        printf("RL_POLICY_READY model=%s fv=%u outer=%u->%u->2 inner=%u->%u->4 mixer=v%u limit=%.1fdeg\n",
               rl_model_path, pm.outer_feature_version,
               pm.outer_actor_dim, pm.outer_hidden_dim,
               pm.inner_actor_dim, pm.inner_hidden_dim,
               pm.mixer_version, pm.servo_limit_deg);
    }

    // 2. Initialize RL Vision Frontend (traditional green beacon + Kalman; YoloGate interface preserved)
    rl_vision::RlVisionConfig vcfg{};
    vcfg.camera.fx = cam_fx;
    vcfg.camera.fy = cam_fy;
    vcfg.camera.cx = cam_cx;
    vcfg.camera.cy = cam_cy;
    vcfg.camera.crop_width = static_cast<int>(g_crop_width);
    vcfg.detector.full_frame_stride = static_cast<int>(full_frame_stride);
    vcfg.detector.yuv_y_min = static_cast<int>(yuv_y_min);
    vcfg.detector.yuv_u_max = static_cast<int>(yuv_u_max);
    vcfg.detector.yuv_v_max = static_cast<int>(yuv_v_max);
    vcfg.detector.yuv_chroma_excess_min = static_cast<int>(yuv_chroma_excess_min);
    vcfg.detector.enable_white_core_fusion = white_core_fusion;
    vcfg.yolo_gate.enabled = g_yolo_gate_on;
    if (policy.is_loaded()) {
        vcfg.invert_180 = policy.meta().invert_180;
        vcfg.cam_pitch_nom_deg = policy.meta().cam_pitch_nom_deg;
        vcfg.cam_yaw_nom_deg = policy.meta().cam_yaw_nom_deg;
        vcfg.outer_feature_version = static_cast<int>(policy.meta().outer_feature_version);
    }
    rl_vision::RlVisionFrontend vision(vcfg);

    // 3. Open UART v2.1 serial port & optional blackbox CSV logs
    rl_vision::UartV2Serial uart;
    if (uart_enable) {
        if (!uart.open_port(uart_dev, static_cast<int>(uart_baud))) {
            fprintf(stderr, "UART_OPEN_FAILED dev=%s baud=%u\n", uart_dev, uart_baud);
            return 3;
        }
        printf("UART_V2_READY dev=%s baud=%u rate=%uHz\n", uart_dev, uart_baud, uart_rate_hz);
    }

    FILE* mcu_csv = nullptr;
    FILE* vis_csv = nullptr;
    bool session_active = false;
    bool prev_trig_bit = false;
    double cooldown_until_s = -1.0;
    double session_start_s = 0.0;
    double impact_stop_at_s = -1.0;
    std::deque<std::string> vis_preroll;

    static const char* kMcuHeader =
        "nano_rx_us,mcu_us,seq,state,flags,vbat_mv,roll_deg,pitch_deg,yaw_deg,"
        "gx,gy,gz,ax,ay,az,fin_out0,fin_out1,fin_out2,fin_out3,last_rx_seq,last_rx_age_us\n";
    static const char* kVisHeader =
        "nano_us,frame_id,tx_seq,on_rail,vis_us,rl_us,det,locked,u_px,v_px,r_px,area_px,core_px,"
        "dx,dy,vdx,vdy,r_norm,age_norm,t_air_norm,drag_ema,lam_dot_x,lam_dot_y,vis_r_dot,plate_dx,plate_dy,"
        "outer_x,outer_y,act_p,act_y,act_r,act_w,fin_cmd0,fin_cmd1,fin_cmd2,fin_cmd3\n";

    auto start_flight_session = [&](double t_now) {
        mkdir(flight_log_root, 0755);
        char ts_buf[32] = {};
        const time_t now_t = time(nullptr);
        struct tm tmv {};
        localtime_r(&now_t, &tmv);
        strftime(ts_buf, sizeof(ts_buf), "%Y%m%d_%H%M%S", &tmv);
        const std::string log_dir = std::string(flight_log_root) + "/flight_" + ts_buf + "_" + std::to_string(static_cast<long>(getpid()));
        mkdir(log_dir.c_str(), 0755);
        if (flight_log_enable) {
            mcu_csv = fopen((log_dir + "/mcu_telemetry.csv").c_str(), "w");
            vis_csv = fopen((log_dir + "/vision_rl.csv").c_str(), "w");
            if (mcu_csv) {
                fputs(kMcuHeader, mcu_csv);
                uart.flush_preroll_to_csv(mcu_csv);
            }
            if (vis_csv) {
                fputs(kVisHeader, vis_csv);
                for (const auto& row : vis_preroll) fputs(row.c_str(), vis_csv);
                vis_preroll.clear();
                fflush(vis_csv);
            }
        }
        {
            std::lock_guard<std::mutex> lk(avi_mutex);
            avi = AviMjpegWriter{};
            recording_dir = log_dir;
            avi_active.store(true, std::memory_order_relaxed);
        }
        session_active = true;
        session_start_s = t_now;
        impact_stop_at_s = -1.0;
        printf("TRIGGER_START dir=%s (flushed 2.5s pre-roll)\n", log_dir.c_str());
    };

    auto stop_flight_session = [&](double t_now, const char* reason) {
        avi_active.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(avi_mutex);
            avi.finish();
            avi = AviMjpegWriter{};
        }
        if (mcu_csv) { fflush(mcu_csv); fsync(fileno(mcu_csv)); fclose(mcu_csv); mcu_csv = nullptr; }
        if (vis_csv) { fflush(vis_csv); fsync(fileno(vis_csv)); fclose(vis_csv); vis_csv = nullptr; }
        sync();
        session_active = false;
        impact_stop_at_s = -1.0;
        cooldown_until_s = t_now + static_cast<double>(trigger_cooldown_s);
        printf("TRIGGER_STOP reason=%s cooldown=%us\n", reason, trigger_cooldown_s);
    };

    if (!trigger_mode && flight_log_enable) {
        mkdir(flight_log_root, 0755);
        char ts_buf[32] = {};
        const time_t now_t = time(nullptr);
        struct tm tmv {};
        localtime_r(&now_t, &tmv);
        strftime(ts_buf, sizeof(ts_buf), "%Y%m%d_%H%M%S", &tmv);
        const std::string log_dir = std::string(flight_log_root) + "/manual_" + ts_buf + "_" + std::to_string(static_cast<long>(getpid()));
        mkdir(log_dir.c_str(), 0755);
        mcu_csv = fopen((log_dir + "/mcu_telemetry.csv").c_str(), "w");
        vis_csv = fopen((log_dir + "/vision_rl.csv").c_str(), "w");
        if (mcu_csv) fputs(kMcuHeader, mcu_csv);
        if (vis_csv) fputs(kVisHeader, vis_csv);
        printf("FLIGHT_LOG_READY dir=%s\n", log_dir.c_str());
    } else if (trigger_mode) {
        printf("TRIGGER_MODE_READY cooldown=%us (2.5s pre-roll + impact auto-save armed)\n", trigger_cooldown_s);
    }

    // 4. Bind HTTP preview socket (port 8081) BEFORE VI/VENC init (exact greenTarget order)
    int server = -1;
    if (g_display_on) {
        server = socket(AF_INET, SOCK_STREAM, 0);
        if (server < 0) return 2;
        int reuse = 1;
        setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(8081);
        const char* web_ip = getenv("WEB_IP_BIND") ? getenv("WEB_IP_BIND") : argv[1];
        if (!strcmp(web_ip, "auto") || !strcmp(web_ip, "0.0.0.0")) address.sin_addr.s_addr = INADDR_ANY;
        else if (inet_pton(AF_INET, web_ip, &address.sin_addr) != 1) { perror("HTTP parse"); close(server); return 2; }
        if (bind(server, reinterpret_cast<sockaddr*>(&address), sizeof(address)) || listen(server, 4)) {
            perror("HTTP bind");
            close(server);
            return 2;
        }
        printf("WEB_BIND ip=%s port=8081\n", web_ip);
    }

    // 5. Initialize SG2002 GC4653 720P_60FPS (+36MHz clock -> ~80fps) VI + VENC
    SAMPLE_INI_CFG_S ini{};
    SAMPLE_VI_CONFIG_S cfg{};
    if (SAMPLE_COMM_VI_ParseIni(&ini)) { if (server >= 0) close(server); return 3; }
    ini.enSnsType[0] = GCORE_GC4653_MIPI_720P_60FPS_10BIT;
    CVI_VI_SetDevNum(ini.devNum);
    if (SAMPLE_COMM_VI_IniToViCfg(&ini, &cfg)) { if (server >= 0) close(server); return 3; }

    SIZE_S size{1280, 720};
    if (SAMPLE_PLAT_SYS_INIT(size)) { if (server >= 0) close(server); return 4; }
    if (SAMPLE_PLAT_VI_INIT(&cfg)) { SAMPLE_COMM_SYS_Exit(); if (server >= 0) close(server); return 5; }

    signal(SIGTERM, stop_sig);
    signal(SIGINT, stop_sig);
    signal(SIGPIPE, SIG_IGN);

    VI_CHN_ATTR_S vi{};
    int rc = CVI_VI_GetChnAttr(0, 0, &vi);
    vi.u32Depth = 2;
    if (!rc) rc = CVI_VI_SetChnAttr(0, 0, &vi);

    VENC_CHN_ATTR_S attr{};
    attr.stVencAttr.enType = PT_JPEG;
    attr.stVencAttr.u32MaxPicWidth = attr.stVencAttr.u32PicWidth = size.u32Width;
    attr.stVencAttr.u32MaxPicHeight = attr.stVencAttr.u32PicHeight = size.u32Height;
    attr.stVencAttr.u32BufSize = 2 * 1024 * 1024;
    attr.stVencAttr.bByFrame = CVI_TRUE;
    attr.stVencAttr.stAttrJpege.bSupportDCF = CVI_FALSE;
    attr.stVencAttr.stAttrJpege.stMPFCfg.u8LargeThumbNailNum = 0;
    attr.stVencAttr.stAttrJpege.enReceiveMode = VENC_PIC_RECEIVE_SINGLE;
    attr.stGopAttr.enGopMode = VENC_GOPMODE_NORMALP;

    bool created = false;
    if (g_display_on || recording_enabled || trigger_mode) {
        if (!rc) { rc = CVI_VENC_CreateChn(0, &attr); created = (rc == 0); }
        if (!rc) {
            VENC_JPEG_PARAM_S jpeg{};
            rc = CVI_VENC_GetJpegParam(0, &jpeg);
            if (!rc) { jpeg.u32Qfactor = quality; rc = CVI_VENC_SetJpegParam(0, &jpeg); }
        }
        if (rc) running = 0;
    }

    std::thread server_thread;
    std::thread encoder_thread;
    if (g_display_on && server >= 0) server_thread = std::thread(http_server, server);
    if (created) encoder_thread = std::thread(encoder_worker);

    printf("CAMERA_READY display=%s osd=%s recorder=%s detect=%s rl=%s yolo_gate=%s\n",
           g_display_on ? "on" : "off", g_osd_on ? "on" : "off",
           recording_enabled ? "on" : "off", g_detect_on ? "on" : "off",
           g_rl_on ? "on" : "off", g_yolo_gate_on ? "on" : "off");

    unsigned long count = 0, dups = 0, timeouts = 0, frame_idx = 0;
    unsigned long det_calls = 0, det_hits = 0, rl_steps = 0, flush_tick = 0;
    double vis_ms_sum = 0.0, rl_ms_sum = 0.0, last_vis_us = 0.0;
    uint64_t firstpts = 0, lastpts = 0, last_win_pts = 0;
    double start = now_s(), report = start, next_rl_t = start;
    unsigned long last_encoded = 0, last_frame_count = 0;
    bool diag_applied = false, tuning_failed = false;
    uint8_t uart_seq = 0;
    const double rl_dt = 1.0 / static_cast<double>(uart_rate_hz);

    rl_vision::VisionFrameOutput last_vout{};
    rl_vision::RlPolicyOutput last_rout{};

    while (running) {
        VIDEO_FRAME_INFO_S frame{};
        if (CVI_VI_GetChnFrame(0, 0, &frame, 1000)) { if (running) ++timeouts; continue; }
        const double t = now_s();

        if (!diag_applied && t - start > 2.0) {
            diag_applied = true;
            ISP_EXPOSURE_ATTR_S ae{};
            int ae_rc = CVI_ISP_GetExposureAttr(0, &ae);
            if (!ae_rc && !strcmp(exposure_mode, "manual")) {
                ae.enOpType = OP_TYPE_MANUAL;
                ae.stManual.enGainType = AE_TYPE_GAIN;
                ae.stManual.enExpTimeOpType = ae.stManual.enAGainOpType =
                    ae.stManual.enDGainOpType = ae.stManual.enISPDGainOpType = OP_TYPE_MANUAL;
                ae.stManual.u32ExpTime = manual_exp;
                ae.stManual.u32AGain = manual_again;
                ae.stManual.u32DGain = manual_dgain;
                ae.stManual.u32ISPDGain = manual_ispgain;
                ae_rc = CVI_ISP_SetExposureAttr(0, &ae);
                printf("EXPOSURE_SET us=%u again=%u dgain=%u isp_gain=%u rc=%x\n",
                       manual_exp, manual_again, manual_dgain, manual_ispgain, ae_rc);
            } else if (!ae_rc && !strcmp(exposure_mode, "auto")) {
                ae.enOpType = OP_TYPE_AUTO;
                if (auto_exp) { ae.stAuto.stExpTimeRange.u32Max = auto_exp; if (ae.stAuto.stExpTimeRange.u32Min > auto_exp) ae.stAuto.stExpTimeRange.u32Min = auto_exp; }
                ae_rc = CVI_ISP_SetExposureAttr(0, &ae);
                printf("RECORD80_AE_AUTO_LIMIT exp_max=%u again_max=%u dgain_max=%u isp_gain_max=%u rc=0x%x\n",
                       auto_exp, auto_again, auto_dgain, auto_ispgain, ae_rc);
            }
            if (ae_rc) { tuning_failed = true; running = 0; }
            if (!strcmp(blc_mode, "manual")) {
                ISP_BLACK_LEVEL_ATTR_S blc{};
                if (CVI_ISP_GetBlackLevelAttr(0, &blc) == 0) {
                    blc.Enable = CVI_TRUE; blc.enOpType = OP_TYPE_MANUAL;
                    blc.stManual.OffsetR = blc_r; blc.stManual.OffsetGr = blc_gr;
                    blc.stManual.OffsetGb = blc_gb; blc.stManual.OffsetB = blc_b;
                    CVI_ISP_SetBlackLevelAttr(0, &blc);
                }
            }
            if (!g_tnr_on) {
                ISP_TNR_ATTR_S tnr{};
                if (CVI_ISP_GetTNRAttr(0, &tnr) == 0) {
                    tnr.Enable = CVI_FALSE;
                    printf("ISP_TNR_DISABLED rc=0x%x\n", CVI_ISP_SetTNRAttr(0, &tnr));
                }
            }
        }

        if (t - start < 4.0) { CVI_VI_ReleaseChnFrame(0, 0, &frame); continue; }
        if (!count) { firstpts = frame.stVFrame.u64PTS; last_win_pts = firstpts; report = t; next_rl_t = t; }
        else if (frame.stVFrame.u64PTS <= lastpts) ++dups;
        lastpts = frame.stVFrame.u64PTS; ++count;

        const unsigned W = frame.stVFrame.u32Width, H = frame.stVFrame.u32Height;
        const bool do_detect = g_detect_on && ((frame_idx++ % g_detect_stride) == 0);
        if (do_detect) {
            const unsigned sy = frame.stVFrame.u32Length[0] ? frame.stVFrame.u32Length[0] : frame.stVFrame.u32Stride[0] * H;
            const unsigned su = frame.stVFrame.u32Length[1] ? frame.stVFrame.u32Length[1] : frame.stVFrame.u32Stride[1] * ((H + 1) / 2);
            unsigned char* y_va = map_cached(frame.stVFrame.u64PhyAddr[0], sy);
            unsigned char* uv_va = map_cached(frame.stVFrame.u64PhyAddr[1], su);
            if (y_va && uv_va) {
                CVI_SYS_IonInvalidateCache(frame.stVFrame.u64PhyAddr[0], y_va, sy);
                CVI_SYS_IonInvalidateCache(frame.stVFrame.u64PhyAddr[1], uv_va, su);

                rl_vision::ImageView img{};
                img.format = rl_vision::PixelFormat::kNV12;
                img.width = static_cast<int>(W);
                img.height = static_cast<int>(H);
                img.data0 = y_va;
                img.data1 = uv_va;
                img.stride0 = static_cast<int>(frame.stVFrame.u32Stride[0]);
                img.stride1 = static_cast<int>(frame.stVFrame.u32Stride[1]);
                img.crop_width = static_cast<int>(g_crop_width);

                const double tv0 = now_s();
                last_vout = vision.process_frame(img, t);
                const double vis_dt_ms = (now_s() - tv0) * 1000.0;
                last_vis_us = vis_dt_ms * 1000.0;
                vis_ms_sum += vis_dt_ms;
                ++det_calls;
                if (last_vout.detection.detected) ++det_hits;

                // Optional OSD box (OFF when osd_enable: false so recorded AVI is 100% clean)
                if (g_osd_on && (g_display_on || recording_enabled) && last_vout.detection.detected) {
                    const int cxp = static_cast<int>(std::lround(last_vout.detection.u_px));
                    const int cyp = static_cast<int>(std::lround(last_vout.detection.v_px));
                    int rp = static_cast<int>(std::lround(last_vout.detection.radius_px)) + 8;
                    if (rp < 14) rp = 14;
                    const int x0 = std::max(0, cxp - rp), x1 = std::min(static_cast<int>(W) - 2, cxp + rp);
                    const int y0 = std::max(0, cyp - rp), y1 = std::min(static_cast<int>(H) - 2, cyp + rp);
                    const unsigned ystride = frame.stVFrame.u32Stride[0];
                    for (int k = 0; k < 3; ++k) {
                        const int ya = y0 + k, yb = y1 - k, xa = x0 + k, xb = x1 - k;
                        if (ya >= 0 && ya < static_cast<int>(H)) for (int x = x0; x <= x1; ++x) y_va[static_cast<size_t>(ya) * ystride + x] = 255;
                        if (yb >= 0 && yb < static_cast<int>(H)) for (int x = x0; x <= x1; ++x) y_va[static_cast<size_t>(yb) * ystride + x] = 255;
                        if (xa >= 0 && xa < static_cast<int>(W)) for (int y = y0; y <= y1; ++y) y_va[static_cast<size_t>(y) * ystride + xa] = 255;
                        if (xb >= 0 && xb < static_cast<int>(W)) for (int y = y0; y <= y1; ++y) y_va[static_cast<size_t>(y) * ystride + xb] = 255;
                    }
                    CVI_SYS_IonFlushCache(frame.stVFrame.u64PhyAddr[0], y_va, sy);
                }
            }
        }

        // Hand off frame to async hardware VENC thread (or release immediately in combat mode)
        if (created) {
            std::lock_guard<std::mutex> guard(input_mutex);
            if (has_pending) { CVI_VI_ReleaseChnFrame(0, 0, &pending); ++preview_replaced; }
            pending = frame;
            has_pending = true;
        } else {
            CVI_VI_ReleaseChnFrame(0, 0, &frame);
        }

        // Poll STM32 UART RX (logs every 100Hz CMD 0x02 frame to mcu_telemetry.csv when active)
        const uint64_t t_us = static_cast<uint64_t>(t * 1e6);
        if (uart.is_open()) uart.poll_rx(mcu_csv, t_us);

        // Trigger state machine (CMD 0x02 flags bit5 = 0x20 rising edge: 1st=start, 2nd=stop+cooldown)
        if (trigger_mode && uart.has_mcu()) {
            const auto& mcu = uart.last_mcu();
            const bool trig_bit = ((mcu.flags & 0x20) != 0);
            if (trig_bit && !prev_trig_bit) {
                if (!session_active) {
                    if (t >= cooldown_until_s) {
                        start_flight_session(t);
                    } else {
                        printf("TRIGGER_IGNORED cooldown_left=%.1fs\n", cooldown_until_s - t);
                    }
                } else {
                    stop_flight_session(t, "trigger2");
                }
            }
            prev_trig_bit = trig_bit;

            // Safety net 1: on IMPACT (state==2 or flags bit3), flush immediately & arm 2.0s post-impact auto-save
            if (session_active) {
                const bool impact = (mcu.state == 2) || ((mcu.flags & 0x08) != 0);
                if (impact && impact_stop_at_s < 0.0) {
                    if (mcu_csv) { fflush(mcu_csv); fsync(fileno(mcu_csv)); }
                    if (vis_csv) { fflush(vis_csv); fsync(fileno(vis_csv)); }
                    impact_stop_at_s = t + 2.0;
                    printf("IMPACT_DETECTED flushed CSVs, auto-stop armed in 2.0s\n");
                }
                if ((impact_stop_at_s > 0.0 && t >= impact_stop_at_s) || (t - session_start_s >= 30.0)) {
                    stop_flight_session(t, (impact_stop_at_s > 0.0 && t >= impact_stop_at_s) ? "impact_postroll" : "max_30s_safety");
                }
            }
        }

        // 50Hz RL Policy inference + UART v2 TX + full-state vision_rl.csv logging
        if (g_rl_on && policy.is_loaded() && t >= next_rl_t) {
            while (next_rl_t <= t) next_rl_t += rl_dt;
            rl_vision::ImuSample imu{};
            bool on_rail = false;
            if (uart.has_mcu()) {
                imu = rl_vision::mcu_payload_to_imu(uart.last_mcu());
                on_rail = (uart.last_mcu().state == 0) || ((uart.last_mcu().flags & 0x01) != 0);
            } else {
                imu.g_body[2] = -1.0f;
            }
            const double tr0 = now_s();
            last_rout = policy.step(vision, imu, on_rail, static_cast<float>(rl_dt), t);
            const double rl_dt_ms = (now_s() - tr0) * 1000.0;
            rl_ms_sum += rl_dt_ms;
            ++rl_steps;

            const uint8_t servo_seq = uart_seq;
            if (uart.is_open()) {
                uart.send_frame(rl_vision::uart_v2::encode_servo(uart_seq++, static_cast<uint16_t>(rl_dt * 1000.0), last_rout.fin_deg, policy.meta().servo_limit_deg));
                uart.send_frame(rl_vision::uart_v2::encode_target(uart_seq++, last_vout.uart_telemetry));
            }

            if (flight_log_enable) {
                const auto mem = vision.current_outer_memory();
                char row[512];
                const int n = snprintf(row, sizeof(row),
                    "%llu,%lu,%u,%d,%.0f,%.0f,%d,%d,%.2f,%.2f,%.2f,%d,%d,"
                    "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                    "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f\n",
                    static_cast<unsigned long long>(t_us), count, static_cast<unsigned>(servo_seq), on_rail ? 1 : 0,
                    last_vis_us, rl_dt_ms * 1000.0,
                    last_vout.detection.detected ? 1 : 0, last_vout.track.locked ? 1 : 0,
                    last_vout.detection.u_px, last_vout.detection.v_px, last_vout.detection.radius_px,
                    last_vout.detection.area_px, last_vout.detection.core_px,
                    last_vout.rl_obs.dx, last_vout.rl_obs.dy, last_vout.rl_obs.vdx, last_vout.rl_obs.vdy,
                    last_vout.rl_obs.r_norm, last_vout.rl_obs.age_norm,
                    mem.t_air_norm, mem.drag_decel_ema, mem.lam_dot_x, mem.lam_dot_y,
                    mem.vis_r_dot, mem.plate_mem_dx, mem.plate_mem_dy,
                    last_rout.outer_cmd_norm[0], last_rout.outer_cmd_norm[1],
                    last_rout.inner_act_4dof[0], last_rout.inner_act_4dof[1],
                    last_rout.inner_act_4dof[2], last_rout.inner_act_4dof[3],
                    last_rout.fin_deg[0], last_rout.fin_deg[1], last_rout.fin_deg[2], last_rout.fin_deg[3]);
                if (n > 0) {
                    if (vis_csv) {
                        fputs(row, vis_csv);
                    } else if (trigger_mode) {
                        if (vis_preroll.size() >= 125) vis_preroll.pop_front(); // 2.5s @ 50Hz
                        vis_preroll.emplace_back(row, static_cast<size_t>(n));
                    }
                }
            }

            // Periodic power-loss protection: fflush every 0.2s, fsync to NAND every 0.5s
            ++flush_tick;
            if ((flush_tick % 10) == 0) {
                if (mcu_csv) fflush(mcu_csv);
                if (vis_csv) fflush(vis_csv);
            }
            if ((flush_tick % 25) == 0) {
                if (mcu_csv) fsync(fileno(mcu_csv));
                if (vis_csv) fsync(fileno(vis_csv));
            }
        }

        if (t - report >= 5.0 && count > 1) {
            const unsigned long enc = encoded.load();
            const double dt_w = t - report;
            const double wfps = static_cast<double>(count - last_frame_count) / dt_w;
            const double wpts = (last_win_pts && lastpts > last_win_pts)
                ? static_cast<double>(count - last_frame_count) * 1e6 / static_cast<double>(lastpts - last_win_pts) : 0.0;
            printf("capture_frames=%lu host_fps=%.2f pts_fps=%.2f dups=%lu encoded=%lu enc_fps=%.1f vis_ms=%.2f rl_ms=%.2f det=%lu/%lu dx=%+.3f dy=%+.3f fins=(%+.1f,%+.1f,%+.1f,%+.1f) uart_tx=%llu rx_mcu=%llu\n",
                   count, wfps, wpts, dups, enc, (enc - last_encoded) / dt_w,
                   det_calls ? (vis_ms_sum / det_calls) : 0.0,
                   rl_steps ? (rl_ms_sum / rl_steps) : 0.0,
                   det_hits, det_calls, last_vout.rl_obs.dx, last_vout.rl_obs.dy,
                   last_rout.fin_deg[0], last_rout.fin_deg[1], last_rout.fin_deg[2], last_rout.fin_deg[3],
                   static_cast<unsigned long long>(uart.tx_frames()),
                   static_cast<unsigned long long>(uart.rx_mcu_frames()));
            last_frame_count = count; last_win_pts = lastpts; last_encoded = enc;
            det_calls = 0; det_hits = 0; vis_ms_sum = 0.0; rl_steps = 0; rl_ms_sum = 0.0;
            report = t;
        }
    }

    if (encoder_thread.joinable()) encoder_thread.join();
    uart.close_port();
    if (avi_active.load(std::memory_order_relaxed)) {
        avi_active.store(false, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(avi_mutex);
        if (!avi.finish()) recording_failed = 1;
    }
    if (mcu_csv) fclose(mcu_csv);
    if (vis_csv) fclose(vis_csv);
    { std::lock_guard<std::mutex> guard(input_mutex); if (has_pending) { CVI_VI_ReleaseChnFrame(0, 0, &pending); has_pending = false; } }
    if (server_thread.joinable()) server_thread.join();
    if (created) { CVI_VENC_StopRecvFrame(0); CVI_VENC_DestroyChn(0); }
    SAMPLE_COMM_VI_DestroyIsp(&cfg);
    SAMPLE_COMM_VI_DestroyVi(&cfg);
    SAMPLE_COMM_SYS_Exit();
    printf("stopped frames=%lu encoded=%lu errors=%lu tuning_failed=%d recording_failed=%d\n",
           count, encoded.load(), errors.load(), tuning_failed ? 1 : 0, recording_failed.load());
    return (rc || errors || tuning_failed || recording_failed) ? 1 : 0;
}
