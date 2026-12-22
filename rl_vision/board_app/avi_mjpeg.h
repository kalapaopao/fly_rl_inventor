// Standalone MJPEG AVI muxer with 64KB sequential buffering, periodic fdatasync +
// POSIX_FADV_DONTNEED page-cache eviction (prevents Linux page-cache bloat on 128MB SG2002),
// and automatic power-loss AVI chunk recovery on next boot.
#pragma once
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

class AviMjpegWriter {
    struct Entry { uint32_t offset, size; };
    FILE* file_ = nullptr;
    std::vector<char> io_buf_;
    std::string path_;
    std::vector<Entry> index_;
    long movi_size_pos_ = 0;
    long movi_fourcc_pos_ = 0;
    long avih_us_pos_ = 0;
    long avih_bps_pos_ = 0;
    long avih_frames_pos_ = 0;
    long strh_rate_pos_ = 0;
    long strh_length_pos_ = 0;
    uint64_t first_pts_ = 0, last_pts_ = 0;
    uint32_t max_frame_ = 0;
    double nominal_fps_ = 26.667;
    unsigned unsynced_frames_ = 0;
    bool failed_ = false;

    static bool put(FILE* f, const void* bytes, size_t n) {
        return fwrite(bytes, 1, n, f) == n;
    }
    static bool four(FILE* f, const char* s) { return put(f, s, 4); }
    static bool u16(FILE* f, uint16_t n) {
        unsigned char b[2] = {static_cast<unsigned char>(n),
                              static_cast<unsigned char>(n >> 8)};
        return put(f, b, 2);
    }
    static bool u32(FILE* f, uint32_t n) {
        unsigned char b[4] = {static_cast<unsigned char>(n),
                              static_cast<unsigned char>(n >> 8),
                              static_cast<unsigned char>(n >> 16),
                              static_cast<unsigned char>(n >> 24)};
        return put(f, b, 4);
    }
    static uint32_t read_u32_le(const unsigned char* b) {
        return static_cast<uint32_t>(b[0]) |
               (static_cast<uint32_t>(b[1]) << 8) |
               (static_cast<uint32_t>(b[2]) << 16) |
               (static_cast<uint32_t>(b[3]) << 24);
    }
    bool patch(long offset, uint32_t value) {
        return fseek(file_, offset, SEEK_SET) == 0 && u32(file_, value);
    }
    void sync_and_drop_cache(bool drop_all = false) {
        if (!file_) return;
        fflush(file_);
        const int fd = fileno(file_);
        if (fd >= 0) {
            fdatasync(fd);
#if defined(_POSIX_ADVISORY_INFO) && (_POSIX_ADVISORY_INFO > 0)
            const long pos = drop_all ? 0L : ftell(file_);
            // Keep first 4KB header warm for finish(), evict sequential movi body from page cache
            if (drop_all) {
                posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            } else if (pos > 65536) {
                posix_fadvise(fd, 4096, pos - 4096, POSIX_FADV_DONTNEED);
            }
#endif
        }
    }

    bool start(const std::string& directory) {
        char stamp[32] = {};
        time_t t = time(nullptr);
        struct tm tmv{};
        localtime_r(&t, &tmv);
        strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tmv);
        path_ = directory + "/gc4653_" + stamp + "_" + std::to_string(static_cast<long>(getpid())) + ".avi";
        file_ = fopen(path_.c_str(), "wb");
        if (!file_) { perror("RECORDING_OPEN_FAILED"); return false; }
        io_buf_.resize(65536);
        setvbuf(file_, io_buf_.data(), _IOFBF, io_buf_.size());
        index_.clear();
        index_.reserve(2048);  // Pre-reserve for ~75s @ 26.7fps (zero realloc during flight)
        unsynced_frames_ = 0;

        const uint32_t init_us = static_cast<uint32_t>(1000000.0 / nominal_fps_ + 0.5);
        const uint32_t init_rate = static_cast<uint32_t>(nominal_fps_ * 1000.0 + 0.5);
        bool ok = true;
        ok &= four(file_, "RIFF") && u32(file_, 0) && four(file_, "AVI ");
        ok &= four(file_, "LIST");
        long hdrl_size = ftell(file_);
        ok &= u32(file_, 0) && four(file_, "hdrl");
        ok &= four(file_, "avih") && u32(file_, 56);
        avih_us_pos_ = ftell(file_);
        ok &= u32(file_, init_us);  // replaced with measured encoded FPS on close
        avih_bps_pos_ = ftell(file_);
        ok &= u32(file_, 0) && u32(file_, 0) && u32(file_, 0x10);
        avih_frames_pos_ = ftell(file_);
        ok &= u32(file_, 0) && u32(file_, 0) && u32(file_, 1);
        ok &= u32(file_, 0) && u32(file_, 1280) && u32(file_, 720);
        for (int i = 0; i < 4; ++i) ok &= u32(file_, 0);
        ok &= four(file_, "LIST");
        long strl_size = ftell(file_);
        ok &= u32(file_, 0) && four(file_, "strl");
        ok &= four(file_, "strh") && u32(file_, 56);
        ok &= four(file_, "vids") && four(file_, "MJPG");
        ok &= u32(file_, 0) && u16(file_, 0) && u16(file_, 0);
        ok &= u32(file_, 0) && u32(file_, 1000);
        strh_rate_pos_ = ftell(file_);
        ok &= u32(file_, init_rate) && u32(file_, 0);
        strh_length_pos_ = ftell(file_);
        ok &= u32(file_, 0) && u32(file_, 0) && u32(file_, 0xffffffff) && u32(file_, 0);
        ok &= u16(file_, 0) && u16(file_, 0) && u16(file_, 1280) && u16(file_, 720);
        ok &= four(file_, "strf") && u32(file_, 40);
        ok &= u32(file_, 40) && u32(file_, 1280) && u32(file_, 720);
        ok &= u16(file_, 1) && u16(file_, 24) && four(file_, "MJPG");
        ok &= u32(file_, 1280 * 720 * 3);
        for (int i = 0; i < 4; ++i) ok &= u32(file_, 0);
        long strl_end = ftell(file_);
        ok &= patch(strl_size, static_cast<uint32_t>(strl_end - strl_size - 4));
        ok &= fseek(file_, strl_end, SEEK_SET) == 0;
        long hdrl_end = ftell(file_);
        ok &= patch(hdrl_size, static_cast<uint32_t>(hdrl_end - hdrl_size - 4));
        ok &= fseek(file_, hdrl_end, SEEK_SET) == 0;
        ok &= four(file_, "LIST");
        movi_size_pos_ = ftell(file_);
        ok &= u32(file_, 0) && four(file_, "movi");
        movi_fourcc_pos_ = ftell(file_) - 4;
        if (!ok) { perror("RECORDING_HEADER_FAILED"); failed_ = true; return false; }
        sync_and_drop_cache(false);
        printf("RECORDING_STARTED file=%s format=MJPEG_AVI size=1280x720 nominal_fps=%.2f\n",
               path_.c_str(), nominal_fps_);
        return true;
    }

public:
    void set_nominal_fps(double fps) {
        if (fps >= 5.0 && fps <= 120.0) nominal_fps_ = fps;
    }

    const std::string& path() const { return path_; }
    size_t frames_written() const { return index_.size(); }

    bool write(const std::string& dir, const unsigned char* jpeg, size_t len, uint64_t pts) {
        if (failed_) return false;
        if (!file_ && !start(dir)) { failed_ = true; return false; }
        // RIFF/AVI 1.0 uses 32-bit offsets. Stop before it can overflow.
        long pos = ftell(file_);
        if (pos < 0 || pos > 3500000000LL || len > 2000000 || index_.size() >= 200000u) {
            fprintf(stderr, "RECORDING_LIMIT_REACHED file=%s\n", path_.c_str());
            failed_ = true;
            return false;
        }
        if (!four(file_, "00dc") || !u32(file_, static_cast<uint32_t>(len)) ||
            !put(file_, jpeg, len) || ((len & 1u) && !u16_padding())) {
            perror("RECORDING_WRITE_FAILED");
            failed_ = true; return false;
        }
        index_.push_back({static_cast<uint32_t>(pos - movi_fourcc_pos_),
                          static_cast<uint32_t>(len)});
        if (index_.size() == 1) first_pts_ = pts;
        last_pts_ = pts;
        if (len > max_frame_) max_frame_ = static_cast<uint32_t>(len);

        // Flush + fdatasync + drop page cache every 15 frames (~0.5s) in background disk thread
        if (++unsynced_frames_ >= 15) {
            unsynced_frames_ = 0;
            sync_and_drop_cache(false);
        }
        return true;
    }

    void flush_now() {
        unsynced_frames_ = 0;
        sync_and_drop_cache(false);
    }

    bool u16_padding() { const unsigned char zero = 0; return put(file_, &zero, 1); }

    bool finish() {
        if (!file_) return !failed_;
        long end_movi = ftell(file_);
        bool ok = !failed_ && end_movi > 0;
        if (ok) {
            ok &= patch(movi_size_pos_, static_cast<uint32_t>(end_movi - movi_size_pos_ - 4));
            ok &= fseek(file_, end_movi, SEEK_SET) == 0;
            ok &= four(file_, "idx1") && u32(file_, static_cast<uint32_t>(index_.size() * 16));
            for (const auto& entry : index_) {
                ok &= four(file_, "00dc") && u32(file_, 0x10) &&
                      u32(file_, entry.offset) && u32(file_, entry.size);
                if (!ok) break;
            }
            long end_file = ftell(file_);
            double fps = nominal_fps_;
            if (index_.size() > 1 && last_pts_ > first_pts_) {
                fps = (index_.size() - 1) * 1000000.0 / static_cast<double>(last_pts_ - first_pts_);
                if (fps < 5.0 || fps > 120.0) fps = nominal_fps_;
            }
            uint32_t rate = static_cast<uint32_t>(fps * 1000.0 + 0.5);
            ok &= patch(avih_us_pos_, static_cast<uint32_t>(1000000.0 / fps + 0.5));
            ok &= patch(avih_bps_pos_, static_cast<uint32_t>(max_frame_ * fps));
            ok &= patch(avih_frames_pos_, static_cast<uint32_t>(index_.size()));
            ok &= patch(strh_rate_pos_, rate);
            ok &= patch(strh_length_pos_, static_cast<uint32_t>(index_.size()));
            ok &= patch(4, static_cast<uint32_t>(end_file - 8));
            sync_and_drop_cache(true);
            if (ok) printf("RECORDING_SAVED file=%s frames=%zu fps=%.3f bytes=%ld\n",
                           path_.c_str(), index_.size(), fps, end_file);
        }
        if (fclose(file_) != 0) ok = false;
        file_ = nullptr;
        if (!ok) fprintf(stderr, "RECORDING_FINALIZE_FAILED file=%s\n", path_.c_str());
        return ok;
    }

    // Self-heal an unfinalized AVI created by sudden mid-flight power loss (RIFF size == 0).
    static bool repair_unfinalized_file(const std::string& avi_path, double fallback_fps = 26.667) {
        FILE* f = fopen(avi_path.c_str(), "r+b");
        if (!f) return false;
        unsigned char hdr[224]{};
        if (fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr)) { fclose(f); return false; }
        if (memcmp(hdr, "RIFF", 4) != 0 || memcmp(hdr + 8, "AVI ", 4) != 0 ||
            memcmp(hdr + 212, "LIST", 4) != 0 || memcmp(hdr + 220, "movi", 4) != 0) {
            fclose(f);
            return false;
        }
        if (read_u32_le(hdr + 4) != 0) {
            fclose(f);  // Already finalized
            return false;
        }

        if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
        const long file_end = ftell(f);
        if (file_end <= 232) { fclose(f); return false; }

        std::vector<Entry> idx;
        uint32_t max_frame = 0;
        long pos = 224;
        while (pos + 8 <= file_end) {
            if (fseek(f, pos, SEEK_SET) != 0) break;
            unsigned char ch[8]{};
            if (fread(ch, 1, 8, f) != 8) break;
            if (memcmp(ch, "00dc", 4) != 0) break;
            const uint32_t len = read_u32_le(ch + 4);
            const long next = pos + 8 + static_cast<long>(len) + static_cast<long>(len & 1u);
            if (len == 0 || len > 2000000u || next > file_end) break;
            idx.push_back({static_cast<uint32_t>(pos - 220), len});
            if (len > max_frame) max_frame = len;
            pos = next;
        }
        if (idx.empty()) { fclose(f); return false; }

        // Truncate any half-written trailing JPEG chunk left by power loss
        fflush(f);
        if (pos < file_end) {
            if (ftruncate(fileno(f), pos) != 0) { fclose(f); return false; }
        }
        if (fseek(f, pos, SEEK_SET) != 0) { fclose(f); return false; }

        bool ok = true;
        ok &= four(f, "idx1") && u32(f, static_cast<uint32_t>(idx.size() * 16));
        for (const auto& e : idx) {
            ok &= four(f, "00dc") && u32(f, 0x10) && u32(f, e.offset) && u32(f, e.size);
            if (!ok) break;
        }
        const long final_end = ftell(f);
        const double fps = (fallback_fps >= 5.0 && fallback_fps <= 120.0) ? fallback_fps : 26.667;
        const uint32_t rate = static_cast<uint32_t>(fps * 1000.0 + 0.5);
        auto patch_f = [&](long off, uint32_t v) { return fseek(f, off, SEEK_SET) == 0 && u32(f, v); };
        ok &= patch_f(216, static_cast<uint32_t>(pos - 220));
        ok &= patch_f(32, static_cast<uint32_t>(1000000.0 / fps + 0.5));
        ok &= patch_f(36, static_cast<uint32_t>(max_frame * fps));
        ok &= patch_f(48, static_cast<uint32_t>(idx.size()));
        ok &= patch_f(128, rate);
        ok &= patch_f(136, static_cast<uint32_t>(idx.size()));
        ok &= patch_f(4, static_cast<uint32_t>(final_end - 8));
        fflush(f);
        fdatasync(fileno(f));
        fclose(f);
        if (ok) {
            printf("AVI_POWERLOSS_REPAIRED file=%s recovered_frames=%zu fps=%.2f\n",
                   avi_path.c_str(), idx.size(), fps);
        }
        return ok;
    }

    static void repair_directory_tree(const std::string& root_dir, double fallback_fps = 26.667) {
        DIR* d = opendir(root_dir.c_str());
        if (!d) return;
        while (struct dirent* ent = readdir(d)) {
            if (ent->d_name[0] == '.') continue;
            const std::string p = root_dir + "/" + ent->d_name;
            struct stat st{};
            if (stat(p.c_str(), &st) != 0) continue;
            if (S_ISDIR(st.st_mode)) {
                DIR* sub = opendir(p.c_str());
                if (!sub) continue;
                while (struct dirent* se = readdir(sub)) {
                    const size_t nl = strlen(se->d_name);
                    if (nl > 4 && strcmp(se->d_name + nl - 4, ".avi") == 0) {
                        repair_unfinalized_file(p + "/" + se->d_name, fallback_fps);
                    }
                }
                closedir(sub);
            } else {
                const size_t nl = strlen(ent->d_name);
                if (nl > 4 && strcmp(ent->d_name + nl - 4, ".avi") == 0) {
                    repair_unfinalized_file(p, fallback_fps);
                }
            }
        }
        closedir(d);
    }

    ~AviMjpegWriter() { if (file_) finish(); }
};
