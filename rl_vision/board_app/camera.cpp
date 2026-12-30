// Unified LicheeRV Nano (SG2002) 80fps GC4653 Camera + RL Vision + RL Policy + UART v2.1.
// Engineered for 128MB Linux RAM budget & gap-free blackbox flight recording:
//   - Full 80fps VI capture -> zero-copy NV12 GreenBeaconDetector + 2D Kalman + RlVisionFrontend
//   - 50Hz Stage 1+2 Hierarchical RL policy (best_hier_v3.rlp) + 100Hz/50Hz UART v2.1
//   - Configurable record_stride (default 3 -> 26.7fps) + Q75 hardware JPEG (~0.65 MB/s SD write)
//   - Pre-allocated fixed 96-slot RAM JPEG ring (~4.5 MB fixed RAM, zero heap allocs in flight,
//     1.5s video pre-roll + 3.6s SD stall elasticity) + dedicated background disk_writer_worker
//   - Zero blocking disk syscalls (no fsync/fseek) on the real-time 80fps/50Hz control thread
//   - Automatic power-loss unfinalized AVI self-repair on boot

#include <arpa/inet.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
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
std::atomic<int> g_http_clients(0);
std::mutex jpeg_mutex;
std::vector<unsigned char> latest;
unsigned long generation = 0;

std::mutex input_mutex;
VIDEO_FRAME_INFO_S pending{};
unsigned long pending_vi_id = 0;
uint64_t pending_nano_us = 0;
bool has_pending = false;

std::atomic<unsigned long> encoded(0), errors(0);
std::atomic<unsigned long> network_sent(0), network_bytes(0), venc_busy_drops(0);
std::atomic<unsigned long> avi_written(0), avi_ring_drops(0), avi_max_q(0);
std::atomic<int> recording_failed(0);

bool recording_enabled = false;
bool g_display_on = true;
bool g_osd_on = false;
bool g_detect_on = true;
bool g_rl_on = true;
bool g_yolo_gate_on = false;
bool g_tnr_on = false;
unsigned g_web_fps = 25;
unsigned g_detect_stride = 1;
unsigned g_record_stride = 3;
unsigned g_crop_width = 1088;

// ---- Fixed-Memory Pre-Allocated JPEG Ring Pool (~4.5 MB fixed RAM, 0 flight mallocs) ----
constexpr size_t kRingSlots = 96;              // 3.6s @ 26.7fps (2.4s @ 40fps)
constexpr size_t kSlotReserveBytes = 48 * 1024;
constexpr size_t kSlotShrinkThresh = 96 * 1024;
constexpr size_t kSlotMaxBytes = 512 * 1024;
constexpr uint64_t kVideoPrerollFrames = 40;   // ~1.5s pre-trigger video kept in RAM

struct JpegSlot {
    std::vector<unsigned char> data;
    unsigned long vi_frame_id = 0;
    uint64_t nano_us = 0;
    uint64_t pts_us = 0;
};

std::array<JpegSlot, kRingSlots> g_ring;
std::mutex ring_mtx;
std::condition_variable ring_cv;
std::condition_variable ring_done_cv;
uint64_t ring_read_seq = 0;
uint64_t ring_write_seq = 0;
bool writer_active = false;
bool writer_closing = false;
bool writer_force_sync = false;
uint64_t writer_stop_seq = 0;
std::string writer_dir;
double writer_nominal_fps = 26.667;
int writer_mcu_sync_fd = -1;
int writer_vis_sync_fd = -1;

// Fixed-size pre-allocated 2.5s Vision/RL CSV pre-roll (128 * 448B = 56 KB static RAM, 0 heap allocs)
struct VisPrerollRing {
    static constexpr size_t kCap = 128;
    static constexpr size_t kRowMax = 448;
    char rows[kCap][kRowMax]{};
    uint16_t lens[kCap]{};
    size_t head = 0;
    size_t count = 0;

    void push(const char* s, size_t n) {
        if (n >= kRowMax) n = kRowMax - 1;
        memcpy(rows[head], s, n);
        rows[head][n] = '\0';
        lens[head] = static_cast<uint16_t>(n);
        head = (head + 1) % kCap;
        if (count < kCap) ++count;
    }

    void flush_to(FILE* fp) {
        if (!fp) return;
        const size_t start = (head + kCap - count) % kCap;
        for (size_t i = 0; i < count; ++i) {
            const size_t idx = (start + i) % kCap;
            fwrite(rows[idx], 1, lens[idx], fp);
        }
        head = 0;
        count = 0;
        fflush(fp);
    }
};
VisPrerollRing g_vis_preroll;

void stop_sig(int) { running = 0; ring_cv.notify_all(); }
double now_s() { timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

bool has_enough_disk_space(const char* path, uint64_t min_free_mb = 128) {
    struct statvfs vfs{};
    if (statvfs(path, &vfs) != 0) return true;
    const uint64_t free_bytes = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
    return free_bytes >= (min_free_mb * 1024ULL * 1024ULL);
}

// Persistent collision-proof flight session directory (safe across cold boots with no RTC battery!)
std::string make_unique_session_dir(const char* root_dir, const char* prefix) {
    mkdir(root_dir, 0755);
    const std::string seq_file = std::string(root_dir) + "/.next_flight_id";
    unsigned seq = 1;
    if (FILE* rf = fopen(seq_file.c_str(), "r")) {
        if (fscanf(rf, "%u", &seq) != 1 || seq == 0) seq = 1;
        fclose(rf);
    }
    char ts_buf[32] = {};
    const time_t now_t = time(nullptr);
    struct tm tmv{};
    localtime_r(&now_t, &tmv);
    strftime(ts_buf, sizeof(ts_buf), "%Y%m%d_%H%M%S", &tmv);

    std::string dir;
    for (unsigned attempt = 0; attempt < 10000; ++attempt) {
        char buf[128];
        snprintf(buf, sizeof(buf), "%s_%04u_%s", prefix, seq + attempt, ts_buf);
        dir = std::string(root_dir) + "/" + buf;
        if (access(dir.c_str(), F_OK) != 0) {
            seq = seq + attempt + 1;
            break;
        }
    }
    if (FILE* wf = fopen(seq_file.c_str(), "w")) {
        fprintf(wf, "%u\n", seq);
        fflush(wf);
        fdatasync(fileno(wf));
        fclose(wf);
    }
    mkdir(dir.c_str(), 0755);
    return dir;
}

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
    struct ClientGuard {
        ClientGuard() { g_http_clients.fetch_add(1, std::memory_order_relaxed); }
        ~ClientGuard() { g_http_clients.fetch_sub(1, std::memory_order_relaxed); }
    } client_guard;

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
<main><h2>GC4653 · 1280 × 720 · 80 FPS Vision / RL Flight Recorder</h2>
<img src="/live.mjpg" alt="摄像头实时画面">
<p><small>参数由 config.yaml / config_boot.yaml 控制（无客户端连接时零内存拷贝）。单帧抓拍：<a href="/snapshot.jpg" style="color:#6cf">/snapshot.jpg</a></small></p></main></html>)PAGE";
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
    std::vector<unsigned char> jpg;
    jpg.reserve(kSlotReserveBytes);
    while (running) {
        jpg.clear();
        {
            std::lock_guard<std::mutex> guard(jpeg_mutex);
            if (generation != seen && !latest.empty()) {
                seen = generation;
                jpg.assign(latest.begin(), latest.end());
            }
        }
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
        const unsigned sleep_us = (g_web_fps > 0) ? (1000000u / g_web_fps) : 40000u;
        usleep(sleep_us);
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

// Dedicated background SD-card writer thread: drains pre-allocated RAM JPEG ring sequentially
// to MJPEG AVI + video_frames.csv and handles periodic fdatasync + page-cache eviction.
void disk_writer_worker() {
    AviMjpegWriter avi;
    FILE* frame_csv = nullptr;
    std::string active_dir;
    int mcu_sync_fd = -1;
    int vis_sync_fd = -1;
    unsigned sync_counter = 0;

    auto close_active_files = [&]() {
        if (!active_dir.empty()) {
            if (!avi.finish()) recording_failed = 1;
            avi = AviMjpegWriter{};
            active_dir.clear();
        }
        if (frame_csv) {
            fflush(frame_csv);
            fdatasync(fileno(frame_csv));
            fclose(frame_csv);
            frame_csv = nullptr;
        }
        if (mcu_sync_fd >= 0) { fdatasync(mcu_sync_fd); close(mcu_sync_fd); mcu_sync_fd = -1; }
        if (vis_sync_fd >= 0) { fdatasync(vis_sync_fd); close(vis_sync_fd); vis_sync_fd = -1; }
        sync_counter = 0;
    };

    while (true) {
        uint64_t rseq = 0;
        uint64_t qdepth = 0;
        bool do_write = false;
        bool do_close = false;
        bool do_force_sync = false;
        std::string target_dir;
        double nom_fps = 26.667;

        {
            std::unique_lock<std::mutex> lk(ring_mtx);
            ring_cv.wait_for(lk, std::chrono::milliseconds(100), [&]() {
                if (!running && !writer_active) return true;
                if (!writer_active) return false;
                if (writer_force_sync) return true;
                if (writer_closing) return true;
                return ring_read_seq < ring_write_seq;
            });

            if (!writer_active) {
                if (!running) break;
                continue;
            }

            if (active_dir.empty()) {
                target_dir = writer_dir;
                nom_fps = writer_nominal_fps;
                mcu_sync_fd = writer_mcu_sync_fd;
                vis_sync_fd = writer_vis_sync_fd;
                writer_mcu_sync_fd = -1;
                writer_vis_sync_fd = -1;
            }

            if (writer_force_sync) {
                do_force_sync = true;
                writer_force_sync = false;
            }

            const uint64_t limit_seq = writer_closing ? writer_stop_seq : ring_write_seq;
            if (ring_read_seq < limit_seq) {
                rseq = ring_read_seq;
                qdepth = ring_write_seq - ring_read_seq;
                do_write = true;
            } else if (writer_closing) {
                do_close = true;
            } else if (!running) {
                // Emergency process shutdown while session open: drain up to current write_seq
                writer_closing = true;
                writer_stop_seq = ring_write_seq;
                if (ring_read_seq < writer_stop_seq) {
                    rseq = ring_read_seq;
                    qdepth = ring_write_seq - ring_read_seq;
                    do_write = true;
                } else {
                    do_close = true;
                }
            }
        }

        if (!target_dir.empty() && active_dir.empty()) {
            active_dir = target_dir;
            avi = AviMjpegWriter{};
            avi.set_nominal_fps(nom_fps);
            frame_csv = fopen((active_dir + "/video_frames.csv").c_str(), "w");
            if (frame_csv) {
                setvbuf(frame_csv, nullptr, _IOFBF, 16384);
                fputs("avi_idx,vi_frame_id,nano_us,pts_us,jpeg_bytes,ring_depth\n", frame_csv);
            }
        }

        if (do_write) {
            unsigned long cur_max = avi_max_q.load(std::memory_order_relaxed);
            while (qdepth > cur_max && !avi_max_q.compare_exchange_weak(cur_max, static_cast<unsigned long>(qdepth))) {}

            JpegSlot& slot = g_ring[rseq % kRingSlots];
            const size_t avi_idx = avi.frames_written();
            if (!active_dir.empty() && !slot.data.empty()) {
                if (!avi.write(active_dir, slot.data.data(), slot.data.size(), slot.pts_us)) {
                    recording_failed = 1;
                } else {
                    avi_written.fetch_add(1, std::memory_order_relaxed);
                    if (frame_csv) {
                        fprintf(frame_csv, "%zu,%lu,%llu,%llu,%zu,%llu\n",
                                avi_idx, slot.vi_frame_id,
                                static_cast<unsigned long long>(slot.nano_us),
                                static_cast<unsigned long long>(slot.pts_us),
                                slot.data.size(),
                                static_cast<unsigned long long>(qdepth));
                    }
                }
            }
            // Prevent permanent capacity creep if a single bright frame exceeded 96KB
            slot.data.clear();
            if (slot.data.capacity() > kSlotShrinkThresh) {
                std::vector<unsigned char> fresh;
                fresh.reserve(kSlotReserveBytes);
                slot.data.swap(fresh);
            }

            if (++sync_counter >= 15) {
                sync_counter = 0;
                if (frame_csv) { fflush(frame_csv); fdatasync(fileno(frame_csv)); }
                if (mcu_sync_fd >= 0) fdatasync(mcu_sync_fd);
                if (vis_sync_fd >= 0) fdatasync(vis_sync_fd);
            }

            {
                std::lock_guard<std::mutex> lk(ring_mtx);
                ++ring_read_seq;
            }
        }

        if (do_force_sync) {
            avi.flush_now();
            if (frame_csv) { fflush(frame_csv); fdatasync(fileno(frame_csv)); }
            if (mcu_sync_fd >= 0) fdatasync(mcu_sync_fd);
            if (vis_sync_fd >= 0) fdatasync(vis_sync_fd);
        }

        if (do_close) {
            close_active_files();
            std::lock_guard<std::mutex> lk(ring_mtx);
            if (ring_write_seq - ring_read_seq > kVideoPrerollFrames) {
                ring_read_seq = ring_write_seq - kVideoPrerollFrames;
            }
            writer_active = false;
            writer_closing = false;
            writer_dir.clear();
            ring_done_cv.notify_all();
            if (!running) break;
        }
    }

    close_active_files();
}

void encoder_worker() {
    std::vector<unsigned char> enc_buf;
    enc_buf.reserve(kSlotReserveBytes);

    while (running) {
        VIDEO_FRAME_INFO_S frame{};
        unsigned long vi_id = 0;
        uint64_t nano_us = 0;
        bool got = false;
        {
            std::lock_guard<std::mutex> guard(input_mutex);
            if (has_pending) {
                frame = pending;
                vi_id = pending_vi_id;
                nano_us = pending_nano_us;
                has_pending = false;
                got = true;
            }
        }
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
                enc_buf.clear();
                for (unsigned i = 0; i < stream.u32PackCount; ++i) {
                    const auto& p = packets[i];
                    if (p.pu8Addr && p.u32Len >= p.u32Offset) {
                        const size_t chunk = static_cast<size_t>(p.u32Len - p.u32Offset);
                        if (enc_buf.size() + chunk <= kSlotMaxBytes) {
                            enc_buf.insert(enc_buf.end(), p.pu8Addr + p.u32Offset, p.pu8Addr + p.u32Len);
                        }
                    }
                }
                CVI_VENC_ReleaseStream(0, &stream);
                if (enc_buf.size() < 4 || enc_buf[0] != 0xFF || enc_buf[1] != 0xD8) {
                    e = -1;
                } else {
                    // Zero-copy idle web preview: only copy to HTTP buffer when a browser is actually connected
                    if (g_display_on && g_http_clients.load(std::memory_order_relaxed) > 0) {
                        std::lock_guard<std::mutex> guard(jpeg_mutex);
                        latest.assign(enc_buf.begin(), enc_buf.end());
                        ++generation;
                    }

                    // Push into fixed 96-slot RAM ring via O(1) vector swap (zero memcpy, zero SD wait)
                    bool notify_disk = false;
                    {
                        std::lock_guard<std::mutex> lk(ring_mtx);
                        if (!writer_active) {
                            if (ring_write_seq - ring_read_seq >= kVideoPrerollFrames) {
                                ring_read_seq = ring_write_seq - (kVideoPrerollFrames - 1);
                            }
                            JpegSlot& slot = g_ring[ring_write_seq % kRingSlots];
                            slot.data.swap(enc_buf);
                            slot.vi_frame_id = vi_id;
                            slot.nano_us = nano_us;
                            slot.pts_us = frame.stVFrame.u64PTS;
                            ++ring_write_seq;
                        } else if (ring_write_seq - ring_read_seq < kRingSlots) {
                            JpegSlot& slot = g_ring[ring_write_seq % kRingSlots];
                            slot.data.swap(enc_buf);
                            slot.vi_frame_id = vi_id;
                            slot.nano_us = nano_us;
                            slot.pts_us = frame.stVFrame.u64PTS;
                            ++ring_write_seq;
                            notify_disk = true;
                        } else {
                            avi_ring_drops.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    if (notify_disk) ring_cv.notify_one();
                    if (enc_buf.capacity() < kSlotReserveBytes) enc_buf.reserve(kSlotReserveBytes);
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
    std::string cli_record_dir = argv[2];
    if (argc == 5) {
        if (strcmp(argv[4], "--recording-internal") != 0) return 2;
        recording_enabled = true;
    }

    // Parse environment variables populated by start.sh from config.yaml / config_boot.yaml
    unsigned full_frame_stride = 4, yuv_y_min = 45, yuv_u_max = 115, yuv_v_max = 112, yuv_chroma_excess_min = 28;
    bool white_core_fusion = true;
    if (!env_flag("DISPLAY_ENABLE", true, g_display_on) ||
        !env_flag("OSD_ENABLE", false, g_osd_on) ||
        !env_flag("DETECT_ENABLE", true, g_detect_on) ||
        !env_flag("RL_ENABLE", true, g_rl_on) ||
        !env_flag("YOLO_GATE_ENABLE", false, g_yolo_gate_on) ||
        !env_flag("TNR_ENABLE", false, g_tnr_on) ||
        !env_flag("WHITE_CORE_FUSION", true, white_core_fusion) ||
        !env_u32("WEB_FPS", 25, 5, 60, g_web_fps) ||
        !env_u32("DETECT_STRIDE", 1, 1, 10, g_detect_stride) ||
        !env_u32("RECORD_STRIDE", 3, 1, 10, g_record_stride) ||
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
    unsigned max_record_s = 30;
    unsigned uart_baud = 921600, uart_rate_hz = 100;
    const char* uart_dev = getenv("UART_DEVICE") ? getenv("UART_DEVICE") : "/dev/ttyS1";
    const char* rl_model_path = getenv("RL_MODEL_PATH") ? getenv("RL_MODEL_PATH") : "";
    const char* rl_outpost_model_path = getenv("RL_OUTPOST_MODEL_PATH") ? getenv("RL_OUTPOST_MODEL_PATH") : "";
    const char* rl_target_mode_env = getenv("RL_TARGET_MODE") ? getenv("RL_TARGET_MODE") : "auto";
    const char* rl_default_target_env = getenv("RL_DEFAULT_TARGET") ? getenv("RL_DEFAULT_TARGET") : "base";
    float rl_speed_thresh_m_s = 16.5f;
    float rl_drag_thresh_m_s2 = 4.10f;
    float rl_drag_min_m_s2 = 1.20f;
    const char* flight_log_root = getenv("FLIGHT_LOG_ROOT") ? getenv("FLIGHT_LOG_ROOT") : "/root/rl_vision_deploy/flight_logs";
    const char* trigger_file = getenv("TRIGGER_FILE") ? getenv("TRIGGER_FILE") : "/tmp/rl_vision_trigger";
    if (!env_flag("UART_ENABLE", true, uart_enable) ||
        !env_flag("FLIGHT_LOG_ENABLE", true, flight_log_enable) ||
        !env_flag("TRIGGER_MODE", true, trigger_mode) ||
        !env_u32("TRIGGER_COOLDOWN_S", 5, 0, 3600, trigger_cooldown_s) ||
        !env_u32("MAX_RECORD_S", 30, 3, 600, max_record_s) ||
        !env_u32("UART_BAUD", 921600, 9600, 4000000, uart_baud) ||
        !env_u32("UART_RATE_HZ", 100, 1, 200, uart_rate_hz) ||
        !env_f32("RL_SPEED_THRESH_M_S", 16.5f, 8.0f, 30.0f, rl_speed_thresh_m_s) ||
        !env_f32("RL_DRAG_THRESH_M_S2", 4.10f, 1.0f, 15.0f, rl_drag_thresh_m_s2) ||
        !env_f32("RL_DRAG_MIN_M_S2", 1.20f, 0.2f, 5.0f, rl_drag_min_m_s2)) {
        fprintf(stderr, "Invalid UART/RL env parameter\n");
        return 2;
    }
    if (recording_enabled) {
        trigger_mode = false;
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
        !env_u32("RECORD80_JPEG_QUALITY", 75, 50, 95, quality) ||
        !env_u32("RECORD80_AUTO_EXP_MAX_US", 0, 0, 10000, auto_exp) ||
        !env_u32("RECORD80_AUTO_AGAIN_MAX", 0, 0, 16384, auto_again) ||
        !env_u32("RECORD80_AUTO_DGAIN_MAX", 0, 0, 4096, auto_dgain) ||
        !env_u32("RECORD80_AUTO_ISPGAIN_MAX", 0, 0, 4096, auto_ispgain) ||
        !env_u32("RECORD80_MANUAL_EXP_US", 1500, 100, 10000, manual_exp) ||
        !env_u32("RECORD80_MANUAL_AGAIN", 2048, 1024, 16384, manual_again) ||
        !env_u32("RECORD80_MANUAL_DGAIN", 1024, 1024, 4096, manual_dgain) ||
        !env_u32("RECORD80_MANUAL_ISPGAIN", 1024, 1024, 4096, manual_ispgain)) {
        fprintf(stderr, "Invalid RECORD80 tuning value\n");
        return 2;
    }

    setvbuf(stdout, nullptr, _IOLBF, 0);
    signal(SIGPIPE, SIG_IGN);

    // Pre-allocate fixed RAM JPEG ring upfront (~4.5 MB total) so 0 heap allocations occur in flight
    for (auto& slot : g_ring) {
        slot.data.reserve(kSlotReserveBytes);
    }
    latest.reserve(kSlotReserveBytes * 2);

    const double nominal_rec_fps = 80.0 / static_cast<double>(g_record_stride);

    // Auto-repair any unfinalized AVI left on SD card by a hard mid-flight battery disconnect
    AviMjpegWriter::repair_directory_tree(flight_log_root, nominal_rec_fps);
    if (!cli_record_dir.empty() && cli_record_dir != "/tmp") {
        AviMjpegWriter::repair_directory_tree(cli_record_dir, nominal_rec_fps);
    }

    // 1. Load Dual-Target RL Policy (Base + optional Outpost) & Launch-Speed Switcher
    rl_vision::RlPolicyRunner policy;
    rl_vision::TargetSwitchConfig sw_cfg{};
    if (!strcasecmp(rl_target_mode_env, "base")) {
        sw_cfg.mode = rl_vision::TargetSwitchMode::kForceBase;
    } else if (!strcasecmp(rl_target_mode_env, "outpost")) {
        sw_cfg.mode = rl_vision::TargetSwitchMode::kForceOutpost;
    } else {
        sw_cfg.mode = rl_vision::TargetSwitchMode::kAuto;
    }
    sw_cfg.default_target = !strcasecmp(rl_default_target_env, "outpost")
        ? rl_vision::TargetModel::kOutpost : rl_vision::TargetModel::kBase;
    sw_cfg.speed_thresh_m_s = rl_speed_thresh_m_s;
    sw_cfg.drag_thresh_m_s2 = rl_drag_thresh_m_s2;
    sw_cfg.drag_min_valid_m_s2 = rl_drag_min_m_s2;
    rl_vision::RlTargetSwitcher target_switcher(sw_cfg);

    if (g_rl_on) {
        std::string err;
        if (!rl_model_path || !*rl_model_path || !policy.load(rl_model_path, &err)) {
            fprintf(stderr, "RL_POLICY_LOAD_FAILED: %s\n", err.c_str());
            return 3;
        }
        if (rl_outpost_model_path && *rl_outpost_model_path) {
            if (!policy.load_outpost(rl_outpost_model_path, &err)) {
                fprintf(stderr, "RL_OUTPOST_LOAD_FAILED: %s\n", err.c_str());
                return 3;
            }
        }
        policy.set_active_target(target_switcher.state().active);
        const auto& pm = policy.meta();
        printf("RL_POLICY_READY base=%s outpost=%s mode=%s default=%s drag_thr=%.2fm/s2 speed_thr=%.1fm/s "
               "fv=%u outer=%u->%u->2 inner=%u->%u->4 mixer=v%u limit=%.1fdeg\n",
               rl_model_path,
               policy.has_outpost() ? rl_outpost_model_path : "(none)",
               rl_target_mode_env, rl_default_target_env,
               rl_drag_thresh_m_s2, rl_speed_thresh_m_s,
               pm.outer_feature_version,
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
    const char* yolo_color_env = getenv("YOLO_ENEMY_COLOR");
    if (yolo_color_env) {
        if (!strcmp(yolo_color_env, "blue")) vcfg.yolo_gate.enemy_color = rl_vision::EnemyColorFilter::kBlue;
        else if (!strcmp(yolo_color_env, "red")) vcfg.yolo_gate.enemy_color = rl_vision::EnemyColorFilter::kRed;
        else vcfg.yolo_gate.enemy_color = rl_vision::EnemyColorFilter::kAny;
    }
    const char* yolo_model_env = getenv("YOLO_MODEL_PATH");
    if (g_yolo_gate_on) {
        printf("YOLO_GATE_CFG model=%s enemy=%s\n",
               yolo_model_env ? yolo_model_env : "(none)",
               yolo_color_env ? yolo_color_env : "any");
    }
    if (policy.is_loaded()) {
        vcfg.invert_180 = policy.meta().invert_180;
        vcfg.cam_pitch_nom_deg = policy.meta().cam_pitch_nom_deg;
        vcfg.cam_yaw_nom_deg = policy.meta().cam_yaw_nom_deg;
        vcfg.outer_feature_version = static_cast<int>(policy.meta().outer_feature_version);
    }
    rl_vision::RlVisionFrontend vision(vcfg);

    // 3. Open UART v2.1 serial port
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
    std::vector<char> mcu_io_buf(32768);
    std::vector<char> vis_io_buf(32768);
    bool session_active = false;
    double cooldown_until_s = -1.0;
    double last_trigger_edge_s = -10.0;
    double session_start_s = 0.0;
    double impact_stop_at_s = -1.0;
    constexpr double kTriggerDebounceS = 0.25;  // 250ms debounce protects against launch switch bounce

    static const char* kMcuHeader =
        "nano_rx_us,mcu_us,seq,state,flags,vbat_mv,roll_deg,pitch_deg,yaw_deg,"
        "gx,gy,gz,ax,ay,az,fin_out0,fin_out1,fin_out2,fin_out3,last_rx_seq,last_rx_age_us\n";
    static const char* kVisHeader =
        "nano_us,frame_id,tx_seq,on_rail,vis_us,rl_us,det,locked,u_px,v_px,r_px,area_px,core_px,"
        "dx,dy,vdx,vdy,r_norm,age_norm,t_air_norm,drag_ema,lam_dot_x,lam_dot_y,vis_r_dot,plate_dx,plate_dy,"
        "outer_x,outer_y,act_p,act_y,act_r,act_w,fin_cmd0,fin_cmd1,fin_cmd2,fin_cmd3,"
        "yolo_fps,yolo_ms,yolo_boxes,yolo_max_conf,yolo_verified,target_switched,"
        "target_id,target_latched,drag_win,v_est\n";

    auto start_recording_session = [&](double t_now, const char* prefix, const std::string& fixed_dir = "") {
        mkdir(flight_log_root, 0755);
        const char* check_dir = fixed_dir.empty() ? flight_log_root : fixed_dir.c_str();
        if (!has_enough_disk_space(check_dir, 128)) {
            fprintf(stderr, "DISK_LOW_SPACE_ABORT path=%s (<128MB free)\n", check_dir);
            return;
        }
        // Wait at most 200ms if a previous session's idx1 finalize is still completing in background
        {
            std::unique_lock<std::mutex> lk(ring_mtx);
            ring_done_cv.wait_for(lk, std::chrono::milliseconds(200), [&]() { return !writer_active; });
            if (writer_active) {
                fprintf(stderr, "WRITER_BUSY_SKIP\n");
                return;
            }
        }

        const std::string log_dir = fixed_dir.empty() ? make_unique_session_dir(flight_log_root, prefix) : fixed_dir;
        mkdir(log_dir.c_str(), 0755);

        int dup_mcu = -1, dup_vis = -1;
        if (flight_log_enable) {
            mcu_csv = fopen((log_dir + "/mcu_telemetry.csv").c_str(), "w");
            vis_csv = fopen((log_dir + "/vision_rl.csv").c_str(), "w");
            if (mcu_csv) {
                setvbuf(mcu_csv, mcu_io_buf.data(), _IOFBF, mcu_io_buf.size());
                fputs(kMcuHeader, mcu_csv);
                uart.flush_preroll_to_csv(mcu_csv);
                dup_mcu = dup(fileno(mcu_csv));
            }
            if (vis_csv) {
                setvbuf(vis_csv, vis_io_buf.data(), _IOFBF, vis_io_buf.size());
                fputs(kVisHeader, vis_csv);
                g_vis_preroll.flush_to(vis_csv);
                dup_vis = dup(fileno(vis_csv));
            }
        }

        uint64_t preroll_frames = 0;
        {
            std::lock_guard<std::mutex> lk(ring_mtx);
            preroll_frames = ring_write_seq - ring_read_seq;
            writer_dir = log_dir;
            writer_nominal_fps = nominal_rec_fps;
            writer_mcu_sync_fd = dup_mcu;
            writer_vis_sync_fd = dup_vis;
            writer_closing = false;
            writer_force_sync = false;
            writer_active = true;
        }
        ring_cv.notify_one();

        uart.clear_impact_seen();
        session_active = true;
        session_start_s = t_now;
        impact_stop_at_s = -1.0;
        printf("TRIGGER_START dir=%s video_preroll=%llu rec_fps=%.2f max_s=%u\n",
               log_dir.c_str(), static_cast<unsigned long long>(preroll_frames),
               nominal_rec_fps, max_record_s);
    };

    auto stop_recording_session = [&](double t_now, const char* reason) {
        if (!session_active) return;
        if (mcu_csv) { fflush(mcu_csv); fclose(mcu_csv); mcu_csv = nullptr; }
        if (vis_csv) { fflush(vis_csv); fclose(vis_csv); vis_csv = nullptr; }
        {
            std::lock_guard<std::mutex> lk(ring_mtx);
            if (writer_active && !writer_closing) {
                writer_closing = true;
                writer_stop_seq = ring_write_seq;
            }
        }
        ring_cv.notify_one();

        const double dur_s = t_now - session_start_s;
        session_active = false;
        impact_stop_at_s = -1.0;
        cooldown_until_s = t_now + static_cast<double>(trigger_cooldown_s);
        printf("TRIGGER_STOP reason=%s dur=%.2fs avi_written=%lu ring_drops=%lu venc_drops=%lu max_q=%lu cooldown=%us\n",
               reason, dur_s, avi_written.load(), avi_ring_drops.load(),
               venc_busy_drops.load(), avi_max_q.load(), trigger_cooldown_s);
    };

    // Clear any stale bench trigger file left before startup
    if (trigger_file && *trigger_file) unlink(trigger_file);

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
    attr.stVencAttr.u32BufSize = 1024 * 1024;  // 1MB ION bitstream buf (plenty for 25-80KB 720p JPEG)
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
    std::thread disk_writer_thread;
    if (g_display_on && server >= 0) server_thread = std::thread(http_server, server);
    if (created) {
        disk_writer_thread = std::thread(disk_writer_worker);
        encoder_thread = std::thread(encoder_worker);
    }

    if (trigger_mode) {
        printf("TRIGGER_MODE_READY rec_stride=%u(%.1ffps) jpeg_q=%u max_s=%u cooldown=%us ring_slots=%zu(%.1fMB)\n",
               g_record_stride, nominal_rec_fps, quality, max_record_s, trigger_cooldown_s,
               kRingSlots, static_cast<double>(kRingSlots * kSlotReserveBytes) / (1024.0 * 1024.0));
    }

    printf("CAMERA_READY display=%s osd=%s recorder=%s trigger=%s detect=%s rl=%s yolo_gate=%s\n",
           g_display_on ? "on" : "off", g_osd_on ? "on" : "off",
           recording_enabled ? "on" : "off", trigger_mode ? "on" : "off",
           g_detect_on ? "on" : "off", g_rl_on ? "on" : "off", g_yolo_gate_on ? "on" : "off");

    unsigned long count = 0, dups = 0, timeouts = 0, frame_idx = 0;
    unsigned consecutive_vi_err = 0;
    unsigned long det_calls = 0, det_hits = 0, rl_steps = 0, flush_tick = 0;
    double vis_ms_sum = 0.0, rl_ms_sum = 0.0, last_vis_us = 0.0;
    uint64_t firstpts = 0, lastpts = 0, last_win_pts = 0;
    double start = now_s(), report = start, next_rl_t = start, next_tx_t = start;
    unsigned long last_encoded = 0, last_frame_count = 0;
    bool diag_applied = false, tuning_failed = false, manual_started = false;
    uint8_t uart_seq = 0;
    constexpr double rl_dt = 0.02;  // Exact 50Hz RL inference cadence (matches trained obs_stack dt=20ms!)
    const double tx_dt = 1.0 / static_cast<double>(uart_rate_hz);  // High-rate CMD 0x05 TX (default 100Hz = 10ms)

    rl_vision::VisionFrameOutput last_vout{};
    rl_vision::RlPolicyOutput last_rout{};
    rl_vision::TargetSwitchState last_sw_state = target_switcher.state();
    bool prev_rl_on_rail = false;
    bool had_free_flight = false;
    bool has_prev_mcu_us = false;
    uint32_t prev_mcu_us = 0;
    float last_cmd_ax = 0.0f, last_cmd_ay = 0.0f;

    while (running) {
        VIDEO_FRAME_INFO_S frame{};
        if (CVI_VI_GetChnFrame(0, 0, &frame, 1000)) {
            if (running) {
                ++timeouts;
                if (++consecutive_vi_err >= 5) {
                    fprintf(stderr, "VI_FATAL_TIMEOUT consecutive=%u, exiting for watchdog recovery\n", consecutive_vi_err);
                    ++errors;
                    running = 0;
                    break;
                }
            }
            continue;
        }
        consecutive_vi_err = 0;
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
        if (!count) {
            firstpts = frame.stVFrame.u64PTS;
            last_win_pts = firstpts;
            report = t;
            next_rl_t = t;
            next_tx_t = t;
            // Start manual recording session right after 4s ISP/clock settle so AVI FPS is steady
            if (!trigger_mode && !manual_started) {
                manual_started = true;
                if (recording_enabled) {
                    start_recording_session(t, "manual", cli_record_dir);
                } else if (flight_log_enable) {
                    const std::string log_dir = make_unique_session_dir(flight_log_root, "manual");
                    mcu_csv = fopen((log_dir + "/mcu_telemetry.csv").c_str(), "w");
                    vis_csv = fopen((log_dir + "/vision_rl.csv").c_str(), "w");
                    if (mcu_csv) fputs(kMcuHeader, mcu_csv);
                    if (vis_csv) fputs(kVisHeader, vis_csv);
                    printf("FLIGHT_LOG_READY dir=%s\n", log_dir.c_str());
                }
            }
        } else if (frame.stVFrame.u64PTS <= lastpts) {
            ++dups;
        }
        lastpts = frame.stVFrame.u64PTS;
        ++count;
        const uint64_t t_us = static_cast<uint64_t>(t * 1e6);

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
                if (g_osd_on && (g_display_on || recording_enabled || session_active) && last_vout.detection.detected) {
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

        // Hand off every record_stride-th VI frame to hardware VENC (~26.7fps @ stride=3 -> 0 VENC drops!)
        const bool want_encode = created && (((count - 1) % g_record_stride) == 0);
        if (want_encode) {
            std::lock_guard<std::mutex> guard(input_mutex);
            if (has_pending) { CVI_VI_ReleaseChnFrame(0, 0, &pending); ++venc_busy_drops; }
            pending = frame;
            pending_vi_id = count;
            pending_nano_us = t_us;
            has_pending = true;
        } else {
            CVI_VI_ReleaseChnFrame(0, 0, &frame);
        }

        // Poll STM32 UART RX (200Hz CMD 0x02 v2.1 -> feeds RlTargetSwitcher at full 200Hz for ~15-45ms lock!)
        if (uart.is_open()) {
            uart.poll_rx_cb(mcu_csv, t_us, [&](const rl_vision::uart_v2::McuStatePayload& mcu) {
                float dt_imu = 0.005f;  // Default 200Hz
                if (has_prev_mcu_us) {
                    const uint32_t du = mcu.mcu_us - prev_mcu_us;
                    if (du >= 1000u && du <= 100000u) {
                        dt_imu = static_cast<float>(du) * 1e-6f;
                    }
                }
                prev_mcu_us = mcu.mcu_us;
                has_prev_mcu_us = true;

                const rl_vision::ImuSample imu_hi = rl_vision::mcu_payload_to_imu(mcu);
                const bool mcu_on_rail = ((mcu.flags & 0x01u) != 0);
                vision.update_gyro_hint(imu_hi.gyro_rad_s[0], imu_hi.gyro_rad_s[1], imu_hi.gyro_rad_s[2]);

                if (g_rl_on && policy.is_loaded()) {
                    last_sw_state = target_switcher.update(imu_hi, mcu_on_rail, dt_imu);
                    policy.set_active_target(last_sw_state.active);
                    if (last_sw_state.just_latched) {
                        printf("RL_TARGET_LATCHED target=%s reason=%s drag_win=%.2fm/s2 v_est=%.2fm/s rail_v=%.2fm/s sat=%d\n",
                               rl_vision::target_model_name(policy.active_target()),
                               rl_vision::target_switch_reason_name(last_sw_state.reason),
                               last_sw_state.drag_win_avg_m_s2,
                               last_sw_state.v_est_m_s,
                               last_sw_state.rail_v_int_m_s,
                               last_sw_state.rail_saturated ? 1 : 0);
                    }
                }
            });
        }

        // Defensive Trigger State Machine (CMD 0x02 flags bit5 rising edge OR /tmp/rl_vision_trigger)
        if (trigger_mode) {
            unsigned trig_edges = uart.consume_trigger_edges();
            if (trigger_file && *trigger_file && ((count % 4) == 0) && access(trigger_file, F_OK) == 0) {
                if (unlink(trigger_file) == 0) ++trig_edges;
            }

            if (trig_edges > 0) {
                if ((t - last_trigger_edge_s) < kTriggerDebounceS) {
                    printf("TRIGGER_DEBOUNCED dt_ms=%.0f\n", (t - last_trigger_edge_s) * 1000.0);
                } else {
                    last_trigger_edge_s = t;
                    if (!session_active) {
                        if (t >= cooldown_until_s) {
                            start_recording_session(t, "flight");
                        } else {
                            printf("TRIGGER_IGNORED cooldown_left=%.1fs\n", cooldown_until_s - t);
                        }
                    } else {
                        stop_recording_session(t, "trigger2");
                    }
                }
            }

            // Safety nets while recording:
            //   1) Impact detected (state==2 or flags bit3): immediately flush CSVs + force background sync, auto-stop in 2.0s
            //   2) Missing Trigger 2 timeout: hard cap at max_record_s (default 30s) so video always closes cleanly
            if (session_active) {
                if (uart.consume_impact_seen() && impact_stop_at_s < 0.0) {
                    if (mcu_csv) fflush(mcu_csv);
                    if (vis_csv) fflush(vis_csv);
                    {
                        std::lock_guard<std::mutex> lk(ring_mtx);
                        writer_force_sync = true;
                    }
                    ring_cv.notify_one();
                    impact_stop_at_s = t + 2.0;
                    printf("IMPACT_DETECTED flushed buffers, auto-stop armed in 2.0s\n");
                }
                if (impact_stop_at_s > 0.0 && t >= impact_stop_at_s) {
                    stop_recording_session(t, "impact_postroll");
                } else if ((t - session_start_s) >= static_cast<double>(max_record_s)) {
                    stop_recording_session(t, "max_duration_cap");
                }
            }
        }

        // 50Hz Exact Outer-Loop RL Policy inference + immediate CMD 0x05 TX + vision_rl.csv logging
        bool sent_cmd_this_iter = false;
        if (g_rl_on && policy.is_loaded() && t >= next_rl_t) {
            while (next_rl_t <= t) next_rl_t += rl_dt;
            rl_vision::ImuSample imu{};
            bool on_rail = false;
            if (uart.has_mcu()) {
                imu = rl_vision::mcu_payload_to_imu(uart.last_mcu());
                on_rail = ((uart.last_mcu().flags & 0x01u) != 0);
                vision.update_gyro_hint(imu.gyro_rad_s[0], imu.gyro_rad_s[1], imu.gyro_rad_s[2]);
            } else {
                imu.g_body[1] = -1.0f;  // base_link level upright (+Y up -> gravity along -Y)
                last_sw_state = target_switcher.update(imu, on_rail, static_cast<float>(rl_dt));
                policy.set_active_target(last_sw_state.active);
            }
            if (on_rail && !prev_rl_on_rail && had_free_flight) {
                // Reloaded onto launch rail for next shot: wipe previous flight memory cleanly
                vision.reset();
                policy.reset();
                had_free_flight = false;
            }
            if (!on_rail && uart.has_mcu()) {
                had_free_flight = true;
            }
            prev_rl_on_rail = on_rail;

            const double tr0 = now_s();
            last_rout = policy.step(vision, imu, on_rail, static_cast<float>(rl_dt), t);
            const double rl_dt_ms = (now_s() - tr0) * 1000.0;
            rl_ms_sum += rl_dt_ms;
            ++rl_steps;

            constexpr float kOuterOverloadScale = 6.0f;  // Matches STM32 inner_loop_ctrl.c (clamp(cmd / 6.0, -1.5, 1.5))
            last_cmd_ax = on_rail ? 0.0f : (last_rout.outer_cmd_norm[0] * kOuterOverloadScale);
            last_cmd_ay = on_rail ? 0.0f : (last_rout.outer_cmd_norm[1] * kOuterOverloadScale);
            const uint8_t cmd_seq = uart_seq;
            if (uart.is_open()) {
                rl_vision::uart_v2::RlCmdPayload rl_cmd{};
                rl_cmd.vis_detected = last_vout.uart_telemetry.detected;
                rl_cmd.cmd_ax = last_cmd_ax;
                rl_cmd.cmd_ay = last_cmd_ay;
                rl_cmd.vis_yaw_deg = last_vout.uart_telemetry.yaw_deg;
                rl_cmd.vis_pitch_deg = last_vout.uart_telemetry.pitch_deg;
                rl_cmd.vis_dist_m = last_vout.uart_telemetry.dist_m;
                uart.send_frame(rl_vision::uart_v2::encode_rl_cmd(uart_seq++, rl_cmd));
                sent_cmd_this_iter = true;
                next_tx_t = t + tx_dt;
            }

            if (flight_log_enable) {
                const auto mem = vision.current_outer_memory();
                const float yolo_fps_est = (last_vout.yolo_infer_ms > 0.1f) ? (1000.0f / last_vout.yolo_infer_ms) : 0.0f;
                char row[512];
                const int n = snprintf(row, sizeof(row),
                    "%llu,%lu,%u,%d,%.0f,%.0f,%d,%d,%.2f,%.2f,%.2f,%d,%d,"
                    "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                    "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,"
                    "%.1f,%.2f,%d,%.3f,%d,%d,%u,%d,%.3f,%.2f\n",
                    static_cast<unsigned long long>(t_us), count, static_cast<unsigned>(cmd_seq), on_rail ? 1 : 0,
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
                    last_rout.fin_deg[0], last_rout.fin_deg[1], last_rout.fin_deg[2], last_rout.fin_deg[3],
                    yolo_fps_est, last_vout.yolo_infer_ms, last_vout.yolo_boxes, last_vout.yolo_max_conf,
                    last_vout.track.yolo_verified ? 1 : 0, last_vout.track.target_switched ? 1 : 0,
                    static_cast<unsigned>(last_rout.active_target),
                    last_sw_state.latched ? 1 : 0,
                    last_sw_state.drag_win_avg_m_s2,
                    last_sw_state.v_est_m_s);
                if (n > 0) {
                    if (vis_csv) {
                        fwrite(row, 1, static_cast<size_t>(n), vis_csv);
                    } else if (trigger_mode) {
                        g_vis_preroll.push(row, static_cast<size_t>(n));
                    }
                }
            }

            // Non-blocking user-space fflush to kernel buffer every 0.2s (background disk thread does fdatasync)
            if ((++flush_tick % 10) == 0) {
                if (mcu_csv) fflush(mcu_csv);
                if (vis_csv) fflush(vis_csv);
            }
        }

        // High-rate CMD 0x05 refresh (default 100Hz = 10ms) with latest overload cmd + freshest 80fps vision
        // Cuts single-packet-drop recovery from 20ms to 10ms & keeps STM32 uart_rx_age_ms <= 10ms!
        if (!sent_cmd_this_iter && g_rl_on && policy.is_loaded() && uart.is_open() &&
            uart_rate_hz > 50 && t >= next_tx_t) {
            while (next_tx_t <= t) next_tx_t += tx_dt;
            rl_vision::uart_v2::RlCmdPayload rl_cmd{};
            rl_cmd.vis_detected = last_vout.uart_telemetry.detected;
            rl_cmd.cmd_ax = last_cmd_ax;
            rl_cmd.cmd_ay = last_cmd_ay;
            rl_cmd.vis_yaw_deg = last_vout.uart_telemetry.yaw_deg;
            rl_cmd.vis_pitch_deg = last_vout.uart_telemetry.pitch_deg;
            rl_cmd.vis_dist_m = last_vout.uart_telemetry.dist_m;
            uart.send_frame(rl_vision::uart_v2::encode_rl_cmd(uart_seq++, rl_cmd));
        }

        if (t - report >= 5.0 && count > 1) {
            const unsigned long enc = encoded.load();
            const double dt_w = t - report;
            const double wfps = static_cast<double>(count - last_frame_count) / dt_w;
            const double wpts = (last_win_pts && lastpts > last_win_pts)
                ? static_cast<double>(count - last_frame_count) * 1e6 / static_cast<double>(lastpts - last_win_pts) : 0.0;
            printf("capture_frames=%lu host_fps=%.2f pts_fps=%.2f dups=%lu encoded=%lu enc_fps=%.1f avi_w=%lu drops=%lu/%lu rec=%d vis_ms=%.2f rl_ms=%.2f det=%lu/%lu dx=%+.3f dy=%+.3f tgt=%s(%d,v=%.1f) cmd=(%+.2f,%+.2f) uart_tx=%llu rx_mcu=%llu\n",
                   count, wfps, wpts, dups, enc, (enc - last_encoded) / dt_w,
                   avi_written.load(), venc_busy_drops.load(), avi_ring_drops.load(),
                   session_active ? 1 : 0,
                   det_calls ? (vis_ms_sum / det_calls) : 0.0,
                   rl_steps ? (rl_ms_sum / rl_steps) : 0.0,
                   det_hits, det_calls, last_vout.rl_obs.dx, last_vout.rl_obs.dy,
                   rl_vision::target_model_name(last_rout.active_target),
                   last_sw_state.latched ? 1 : 0,
                   last_sw_state.v_est_m_s,
                   last_rout.outer_cmd_norm[0] * 6.0f, last_rout.outer_cmd_norm[1] * 6.0f,
                   static_cast<unsigned long long>(uart.tx_frames()),
                   static_cast<unsigned long long>(uart.rx_mcu_frames()));
            last_frame_count = count; last_win_pts = lastpts; last_encoded = enc;
            det_calls = 0; det_hits = 0; vis_ms_sum = 0.0; rl_steps = 0; rl_ms_sum = 0.0;
            report = t;
        }
    }

    if (encoder_thread.joinable()) encoder_thread.join();
    if (session_active) {
        stop_recording_session(now_s(), "shutdown");
    }
    ring_cv.notify_all();
    if (disk_writer_thread.joinable()) disk_writer_thread.join();

    uart.close_port();
    if (mcu_csv) fclose(mcu_csv);
    if (vis_csv) fclose(vis_csv);
    { std::lock_guard<std::mutex> guard(input_mutex); if (has_pending) { CVI_VI_ReleaseChnFrame(0, 0, &pending); has_pending = false; } }
    if (server_thread.joinable()) server_thread.join();
    if (created) { CVI_VENC_StopRecvFrame(0); CVI_VENC_DestroyChn(0); }
    SAMPLE_COMM_VI_DestroyIsp(&cfg);
    SAMPLE_COMM_VI_DestroyVi(&cfg);
    SAMPLE_COMM_SYS_Exit();
    printf("stopped frames=%lu encoded=%lu avi_written=%lu ring_drops=%lu venc_drops=%lu errors=%lu tuning_failed=%d recording_failed=%d\n",
           count, encoded.load(), avi_written.load(), avi_ring_drops.load(), venc_busy_drops.load(),
           errors.load(), tuning_failed ? 1 : 0, recording_failed.load());
    return (rc || errors || tuning_failed || recording_failed) ? 1 : 0;
}
