# `rl_vision` — LicheeRV Nano 板端 RL 视觉前端（C++17 零依赖）

面向 **LicheeRV Nano (SG2002 / RISC-V C906)** 80fps 实时部署的强化学习（RL）视觉检测、卡尔曼追踪与 RL 观测特征封装库，与本项目仿真训练环境（`dart_rl_env.py`、`outer_loop_env.py`、`rl_policy_controller.py`）**数值定义 100% 对齐**。

---

## 一、核心特性

1. **零外部依赖（纯 C++17）**：不依赖 OpenCV，可直接交叉编译到 LicheeRV Nano（musl/glibc 均可），运行期零堆内存分配。
2. **YUV420（NV21 / I420）直扫**：直接读取 CV181x/SG2002 ISP `VI/VPSS` 输出的 NV21/I420 缓冲区，跳过 YUV→RGB 转换，同时兼容 RGB888/BGR888 离线测试。
3. **抗过曝白心 + 绿晕融合**：解决实机 3ms 曝光下绿灯中心过曝变白导致质心漂移或漏检的问题；仅以真实绿色像素起种，纯白背景灯（无绿晕）不会被误检。
4. **两级 ROI + 粗精搜索加速**：追踪锁定时仅在卡尔曼预测位置周围执行 `stride=1` 局部 ROI 扫描；丢失时自动回退全图 `stride=2` 粗扫 + `stride=1` 局部精修，兼顾 80fps 帧率与亚像素精度。
5. **2D 恒速卡尔曼追踪与门限抗干扰**：支持变帧间隔 `dt`，过滤单帧反光/干扰跳变，并提供短时惯性预测供 ROI 锁定。
6. **异步 TPU YOLO 语义门控（`YoloGate` + `AsyncYoloWorker`）**：支持 VPSS 双通道异步融合（TPU 30~60Hz 跑 INT8 YOLO 检出 `base`/`green_light` 合法区域，CPU 80Hz 主线程仅在门控区域内精扫亚像素绿灯），**零阻塞、彻底抑制远距绿光误检，且 RL 观测接口 100% 不变**。
7. **与 RL 训练环境严格对齐的观测输出**：直接输出 7 维基础视觉观测、Stage 2 v2 外环 8 维记忆/捷联视线角速度特征、完整 22 维 Actor 观测帧，以及兼容 `uart_v2_frames.py` 的 CMD `0x01` 遥测字段。

---

## 二、与仿真 RL 观测的精确对齐表

| 字段 | 数学定义（与 `dart_rl_env.py` / `outer_loop_env.py` 一致） | 范围 |
| :--- | :--- | :--- |
| `detected` | 当前帧有效检测为 `1.0`，丢帧或门限拒收为 `0.0` | `{0, 1}` |
| `dx` | `clamp((u - cx) / (0.5 * W), -1.5, 1.5)`（丢帧时保持上次有效值） | `[-1.5, 1.5]` |
| `dy` | `clamp((cy - v) / (0.5 * H), -1.5, 1.5)`（图像上方为正，丢帧保持） | `[-1.5, 1.5]` |
| `vdx`, `vdy` | `clamp(d(dx,dy)/dt, -5, 5) / 5.0`（支持卡尔曼速度或差分模式，丢帧归零） | `[-1.0, 1.0]` |
| `r_norm` | `clamp(r_px / 120.0, 0.0, 1.0)` | `[0.0, 1.0]` |
| `age_norm` | `clamp((t_now - t_last_valid) / 0.5, 0.0, 1.0)`（未曾捕获时为 `1.0`） | `[0.0, 1.0]` |
| `lam_dot_x/y` | 捷联惯性视线角速度：`0.55 * prev + 0.45 * clamp(cam_s * vd + sign * gyro, -3, 3)` | `[-3.0, 3.0]` |
| `vis_mem_*` | 全程持久化最后一次有效 `(dx, dy, r_norm)` 与 `vis_seen_ever` | 同上 |

---

## 三、目录结构

```text
rl_vision/
├── CMakeLists.txt
├── README.md
├── include/rl_vision/
│   ├── types.hpp                   # 相机内参、ImageView、检测与 RL 观测结构体
│   ├── green_beacon_detector.hpp   # 绿灯鲁棒检测器（NV21/I420/RGB + 过曝融合 + ROI/YoloGate）
│   ├── beacon_kalman_tracker.hpp   # 2D 恒速卡尔曼追踪器
│   ├── yolo_gate.hpp               # 异步 TPU YOLO 门控、Letterbox 坐标映射与非阻塞 Worker
│   └── rl_vision_frontend.hpp      # 一站式 RL 视觉前端（80Hz 视觉 + 50Hz 外环特征）
├── src/
│   ├── green_beacon_detector.cpp
│   ├── beacon_kalman_tracker.cpp
│   ├── yolo_gate.cpp
│   └── rl_vision_frontend.cpp
├── examples/
│   └── nano_rl_vision_demo.cpp     # 80Hz NV21 模拟流与耗时基准
└── tests/
    └── test_rl_vision.cpp          # 单元测试与 RL 数值对齐验证
```

---

## 四、编译与运行

### 1. 本机编译与自测（Windows MSYS2 / Linux）

```bash
cmake -S rl_vision -B rl_vision/build -DCMAKE_BUILD_TYPE=Release
cmake --build rl_vision/build
./rl_vision/build/test_rl_vision
./rl_vision/build/nano_rl_vision_demo
```

### 2. LicheeRV Nano (RISC-V 64) 交叉编译示例

```bash
cmake -S rl_vision -B rl_vision/build_riscv \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=riscv64-unknown-linux-musl-g++ \
  -DCMAKE_CXX_FLAGS="-O3 -march=rv64gc -mabi=lp64d"
cmake --build rl_vision/build_riscv
```

---

## 五、板端接入示例（伪代码）

```cpp
rl_vision::RlVisionConfig cfg;
// 默认已对齐 front_camera.json (1280x720, crop=1088, fx=1023.2, fy=1022.2, cx=643.8, cy=382.8)
rl_vision::RlVisionFrontend vision(cfg);

// 1) 相机线程 (~80Hz)：零拷贝传入 ISP NV21 帧
rl_vision::ImageView img{};
img.format = rl_vision::PixelFormat::kNV21;
img.width = 1280; img.height = 720; img.crop_width = 1088;
img.data0 = y_ptr; img.data1 = vu_ptr; img.stride0 = 1280; img.stride1 = 1280;
auto vis_out = vision.process_frame(img, monotonic_time_s());

// 2) 控制/RL 推理线程 (50Hz)：融合 STM32 上传的 IMU 数据
auto outer_mem = vision.update_outer_memory(imu_sample, on_rail, 0.02f, now_s);
auto actor_frame_22 = vision.build_actor_frame_22(imu_sample, prev_act, flight_t, on_rail, now_s, true);
auto extra_8 = outer_mem.to_array();
// -> 压入 obs_stack 环形队列 -> 送入板端 MLP Actor 推理
```
