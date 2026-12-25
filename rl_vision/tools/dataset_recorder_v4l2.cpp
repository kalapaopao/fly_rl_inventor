// Zero-dependency Linux V4L2 dataset recorder for LicheeRV Nano (GC4653).
// Designed for collecting YOLO training & INT8 calibration datasets with
// locked manual exposure (default 3000 us, matching front_camera.json).
//
// Cross-compile for LicheeRV Nano (RISC-V 64):
//   riscv64-unknown-linux-musl-g++ -std=c++17 -O2 -Wall -Wextra
//       rl_vision/tools/dataset_recorder_v4l2.cpp -o dataset_recorder_v4l2
//
// Usage on board:
//   ./dataset_recorder_v4l2 --dev /dev/video0 --out ./dataset_raw --tag base_far
//       --width 1280 --height 720 --fps 30 --exposure-us 3000 --save-every 6 --duration 60

#if !defined(__linux__)
#include <cstdio>
int main() {
    std::fprintf(stderr, "dataset_recorder_v4l2.cpp requires Linux V4L2 headers (compile on Linux or with RISC-V cross-compiler).\n");
    return 1;
}
#else

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

volatile std::sig_atomic_t g_stop = 0;

void handle_signal(int) {
    g_stop = 1;
}

uint64_t mono_us() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000ULL +
           static_cast<uint64_t>(ts.tv_nsec) / 1000ULL;
}

int xioctl(int fd, unsigned long req, void* arg) {
    int r = 0;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

bool make_dirs(const std::string& path) {
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' || i + 1 == path.size()) {
            if (!cur.empty() && cur != "/") {
                mkdir(cur.c_str(), 0755);
            }
        }
    }
    struct stat st {};
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

struct Config {
    std::string dev = "/dev/video0";
    std::string out_dir = "./dataset_raw";
    std::string tag = "base";
    int width = 1280;
    int height = 720;
    int fps = 30;
    int exposure_us = 1500; // Matches front_camera.json exposure_us_reference
    int save_every = 5;     // Save 1 frame every N captured frames (e.g., 30fps / 5 = 6Hz)
    int duration_s = 60;    // 0 = until Ctrl+C
    std::string pixfmt = "mjpg"; // "mjpg" (recommended, saves .jpg) or "nv21" (saves .nv21)
};

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --dev PATH          V4L2 device (default /dev/video0)\n"
        "  --out DIR           Output root directory (default ./dataset_raw)\n"
        "  --tag NAME          Session tag, e.g. base_far / base_near / negative\n"
        "  --width N           Capture width (default 1280)\n"
        "  --height N          Capture height (default 720)\n"
        "  --fps N             Target capture FPS (default 30)\n"
        "  --exposure-us N     Manual exposure in microseconds, <=0 for auto (default 3000)\n"
        "  --save-every N      Save 1 frame every N frames (default 5)\n"
        "  --duration SEC      Stop after SEC seconds, 0=Ctrl+C (default 60)\n"
        "  --pixfmt mjpg|nv21  Capture pixel format (default mjpg)\n",
        prog);
}

bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return false;
        } else if (a == "--dev") {
            if (auto* v = need_val("--dev")) cfg.dev = v; else return false;
        } else if (a == "--out") {
            if (auto* v = need_val("--out")) cfg.out_dir = v; else return false;
        } else if (a == "--tag") {
            if (auto* v = need_val("--tag")) cfg.tag = v; else return false;
        } else if (a == "--width") {
            if (auto* v = need_val("--width")) cfg.width = std::atoi(v); else return false;
        } else if (a == "--height") {
            if (auto* v = need_val("--height")) cfg.height = std::atoi(v); else return false;
        } else if (a == "--fps") {
            if (auto* v = need_val("--fps")) cfg.fps = std::atoi(v); else return false;
        } else if (a == "--exposure-us") {
            if (auto* v = need_val("--exposure-us")) cfg.exposure_us = std::atoi(v); else return false;
        } else if (a == "--save-every") {
            if (auto* v = need_val("--save-every")) cfg.save_every = std::max(1, std::atoi(v)); else return false;
        } else if (a == "--duration") {
            if (auto* v = need_val("--duration")) cfg.duration_s = std::atoi(v); else return false;
        } else if (a == "--pixfmt") {
            if (auto* v = need_val("--pixfmt")) cfg.pixfmt = v; else return false;
        }
    }
    return true;
}

struct MmapBuffer {
    void* ptr = nullptr;
    size_t len = 0;
};

} // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        return 0;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    // Build session directory: <out_dir>/<tag>_<epoch>/frames
    const std::time_t now_t = std::time(nullptr);
    char ts_buf[32];
    std::strftime(ts_buf, sizeof(ts_buf), "%Y%m%d_%H%M%S", std::localtime(&now_t));
    const std::string session_dir = cfg.out_dir + "/" + cfg.tag + "_" + ts_buf;
    const std::string frames_dir = session_dir + "/frames";
    if (!make_dirs(frames_dir)) {
        std::fprintf(stderr, "Failed to create output directory: %s\n", frames_dir.c_str());
        return 1;
    }

    const int fd = open(cfg.dev.c_str(), O_RDWR | O_NONBLOCK, 0);
    if (fd < 0) {
        std::perror("open video device");
        return 1;
    }

    struct v4l2_format fmt {};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = static_cast<uint32_t>(cfg.width);
    fmt.fmt.pix.height = static_cast<uint32_t>(cfg.height);
    fmt.fmt.pix.pixelformat = (cfg.pixfmt == "nv21") ? V4L2_PIX_FMT_NV21 : V4L2_PIX_FMT_MJPEG;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
        std::perror("VIDIOC_S_FMT");
        close(fd);
        return 1;
    }

    struct v4l2_streamparm sp {};
    sp.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    sp.parm.capture.timeperframe.numerator = 1;
    sp.parm.capture.timeperframe.denominator = static_cast<uint32_t>(std::max(1, cfg.fps));
    xioctl(fd, VIDIOC_S_PARM, &sp); // Best-effort FPS

    // Lock manual exposure to match GC4653 flight settings (default 3000 us)
    if (cfg.exposure_us > 0) {
        struct v4l2_control ctrl {};
        ctrl.id = V4L2_CID_EXPOSURE_AUTO;
        ctrl.value = V4L2_EXPOSURE_MANUAL;
        xioctl(fd, VIDIOC_S_CTRL, &ctrl);

        ctrl.id = V4L2_CID_EXPOSURE_ABSOLUTE;
        ctrl.value = std::max(1, cfg.exposure_us / 100); // V4L2 unit is 100 us
        xioctl(fd, VIDIOC_S_CTRL, &ctrl);
    }

    struct v4l2_requestbuffers req {};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
        std::perror("VIDIOC_REQBUFS");
        close(fd);
        return 1;
    }

    std::vector<MmapBuffer> bufs(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        struct v4l2_buffer b {};
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        b.index = i;
        if (xioctl(fd, VIDIOC_QUERYBUF, &b) < 0) {
            std::perror("VIDIOC_QUERYBUF");
            close(fd);
            return 1;
        }
        bufs[i].len = b.length;
        bufs[i].ptr = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, b.m.offset);
        if (bufs[i].ptr == MAP_FAILED) {
            std::perror("mmap");
            close(fd);
            return 1;
        }
        if (xioctl(fd, VIDIOC_QBUF, &b) < 0) {
            std::perror("VIDIOC_QBUF");
            close(fd);
            return 1;
        }
    }

    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMON, &type) < 0) {
        std::perror("VIDIOC_STREAMON");
        close(fd);
        return 1;
    }

    FILE* csv = std::fopen((session_dir + "/frames.csv").c_str(), "w");
    if (csv) {
        std::fprintf(csv, "saved_idx,capture_idx,mono_us,bytes,filename\n");
    }

    const char* ext = (fmt.fmt.pix.pixelformat == V4L2_PIX_FMT_NV21) ? "nv21" : "jpg";
    std::printf("[recorder] Started -> %s (%ux%u, fmt=%s, save_every=%d, exposure=%dus)\n",
                session_dir.c_str(), fmt.fmt.pix.width, fmt.fmt.pix.height, ext,
                cfg.save_every, cfg.exposure_us);

    const uint64_t t_start = mono_us();
    uint64_t cap_idx = 0;
    uint64_t saved_idx = 0;

    while (!g_stop) {
        if (cfg.duration_s > 0 && (mono_us() - t_start) >= static_cast<uint64_t>(cfg.duration_s) * 1000000ULL) {
            break;
        }

        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(fd, &fds);
        struct timeval tv {0, 200000}; // 200ms timeout
        const int r = select(fd + 1, &fds, nullptr, nullptr, &tv);
        if (r <= 0) continue;

        struct v4l2_buffer b {};
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        if (xioctl(fd, VIDIOC_DQBUF, &b) < 0) {
            if (errno == EAGAIN) continue;
            std::perror("VIDIOC_DQBUF");
            break;
        }

        const uint64_t now_us = mono_us();
        if (cap_idx % static_cast<uint64_t>(cfg.save_every) == 0 && b.bytesused > 0) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "%s_%06llu.%s",
                          cfg.tag.c_str(), static_cast<unsigned long long>(saved_idx), ext);
            const std::string fpath = frames_dir + "/" + fname;
            FILE* fp = std::fopen(fpath.c_str(), "wb");
            if (fp) {
                std::fwrite(bufs[b.index].ptr, 1, b.bytesused, fp);
                std::fclose(fp);
                if (csv) {
                    std::fprintf(csv, "%llu,%llu,%llu,%u,%s\n",
                                 static_cast<unsigned long long>(saved_idx),
                                 static_cast<unsigned long long>(cap_idx),
                                 static_cast<unsigned long long>(now_us),
                                 b.bytesused, fname);
                }
                ++saved_idx;
                if (saved_idx % 20 == 0) {
                    std::printf("[recorder] saved=%llu (captured=%llu, elapsed=%.1fs)\n",
                                static_cast<unsigned long long>(saved_idx),
                                static_cast<unsigned long long>(cap_idx),
                                static_cast<double>(now_us - t_start) * 1e-6);
                }
            }
        }
        ++cap_idx;

        if (xioctl(fd, VIDIOC_QBUF, &b) < 0) {
            std::perror("VIDIOC_QBUF");
            break;
        }
    }

    xioctl(fd, VIDIOC_STREAMOFF, &type);
    for (auto& mb : bufs) {
        if (mb.ptr && mb.ptr != MAP_FAILED) munmap(mb.ptr, mb.len);
    }
    close(fd);
    if (csv) std::fclose(csv);

    std::printf("[recorder] Done. Saved %llu frames to %s\n",
                static_cast<unsigned long long>(saved_idx), frames_dir.c_str());
    return 0;
}
#endif
