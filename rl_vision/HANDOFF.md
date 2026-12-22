# `rl_vision` 交接文档（LicheeRV Nano 80fps 强化学习视觉前端）

> **交接定位**：本文档面向接手 LicheeRV Nano (SG2002 / RISC-V C906) 板端部署、YOLO 门控模型训练与仿真-实机对齐的工程师。  
> **核心原则**：**感知与控制解耦**——视觉模块只如实输出无偏置的绿灯归一化观测与外环捷联特征，重力下坠补偿与落点偏移全部由已训练的 RL 策略完成，**任何视觉升级都不需要重训 RL**。

---

## 一、已完成并验证通过的内容

| 模块 | 文件路径 | 状态 | 说明 |
| :--- | :--- | :---: | :--- |
| **基础类型与相机内参** | `include/rl_vision/types.hpp` | 已完成 | `ImageView`（零拷贝 `NV21 / I420 / RGB888 / BGR888`）、GC4653 内参（`1280×720, crop=1088, fx=1023.2, fy=1022.2, cx=643.8, cy=382.8`）、7 维 `RlVisionObs`、8 维 `RlOuterMemoryFeatures`、UART v2 `CMD 0x01` 遥测结构 |
| **绿灯鲁棒检测器** | `include/rl_vision/green_beacon_detector.hpp`<br/>`src/green_beacon_detector.cpp` | 已完成 | YUV420 直扫（免转 RGB）、过曝白心 + 绿晕融合（仅绿像素起种，忽略纯白灯）、两级 ROI + 粗精搜索、多特征评分与加权亚像素质心、支持 `YoloGate` 门控、运行期零堆内存分配 |
| **2D 恒速卡尔曼追踪器** | `include/rl_vision/beacon_kalman_tracker.hpp`<br/>`src/beacon_kalman_tracker.cpp` | 已完成 | 变帧间隔 `dt`、新息门限抗单帧反光跳变、短时丢帧滑行预测、动态生成 ROI 先验 |
| **异步 TPU YOLO 门控** | `include/rl_vision/yolo_gate.hpp`<br/>`src/yolo_gate.cpp` | 已完成 | `YoloClassId`（`kBase` + `kGreenLight`）、VPSS Letterbox 坐标逆映射 `map_yolo_box_to_camera`、线程安全双缓冲 `YoloGateBuffer`、`IYoloRunner` 推理抽象接口、非阻塞单槽丢旧保新 `AsyncYoloWorker` |
| **RL 视觉前端** | `include/rl_vision/rl_vision_frontend.hpp`<br/>`src/rl_vision_frontend.cpp` | 已完成 | 80Hz `process_frame()` + 50Hz `update_outer_memory()`（支持 v2 8 维与 **v3 11 维**含停机板投影）+ `build_actor_frame_22()` |
| **RL 策略板端推理引擎** | `include/rl_vision/rl_policy_runner.hpp`<br/>`src/rl_policy_runner.cpp`<br/>`tools/export_rl_policy.py` | 已验证 | 纯 C++17 加载 `.rlp` 权重（已导出最佳模型 `outer_hier_20261220_185526`，full DR 90% 落板 / 100% 命中基地），PyTorch vs C++ 最大误差 `< 5e-7` |
| **UART v2 协议编解码** | `include/rl_vision/uart_v2_codec.hpp`<br/>`src/uart_v2_codec.cpp` | 已验证 | 字节级对齐 `uart_v2_frames.py`（`CMD 0x01/0x02/0x03/0x04` + CRC16-CCITT-FALSE + 错帧 1 字节重同步） |
| **端到端验证与部署脚本** | `examples/rl_policy_comm_verify.cpp`<br/>`build_riscv.sh`<br/>`tools/deploy_to_board.py` | 已完成 | 复用 Windows 侧现有 Xuantie-900 工具链一键交叉编译（WSL 零残留），一键 SFTP 部署并在 LicheeRV Nano 实机跑完精度/耗时/通信自检 |
| **单元测试与性能基准** | `tests/test_rl_vision.cpp`<br/>`examples/nano_rl_vision_demo.cpp` | 已验证 | `g++ -std=c++17 -O2 -pthread -Wall -Wextra -Wpedantic` 零警告通过；6 组单测全 `PASS`；160 帧 `1280×720 NV21` 模拟流均耗时 **92.2 µs/帧**（ROI 命中 `159/160`） |
| **板端数据采集工具** | `tools/dataset_recorder_maix.py`<br/>`tools/dataset_recorder_v4l2.cpp`<br/>`tools/README.md` | 已完成 | 锁定 3000 µs（3ms）手动曝光、居中裁剪 `1088×720`、无 OSD 污染，支持 MaixOS/MaixPy、PC OpenCV 与纯 Linux V4L2 |

---

## 二、板端 80fps 推荐并行架构（SG2002）

```text
GC4653 (80fps, 3ms曝光) -> VI -> VPSS 硬件双通道输出（零 CPU 缩放）
  ├─ Ch0: 1280×720 (crop 1088) NV21 ──► CPU 主线程 (80Hz, 12.5ms 预算)
  │     └─ RlVisionFrontend::process_frame()
  │          ├─ 仅在 YoloGate ∩ 卡尔曼 ROI 内 stride=1 精扫绿灯 (~1~2ms)
  │          └─ 50Hz 控制节拍调用 update_outer_memory() + build_actor_frame_22()
  │                -> 送入板端 RL MLP 推理 (<0.3ms) -> UART 发给 STM32
  │
  └─ Ch1: 320×320 或 384×256 RGB   ──► TPU 异步线程 (AsyncYoloWorker, 30~60Hz)
        └─ CviYoloRunner (cviruntime INT8 .cvimodel)
             -> 输出 [base / green_light] 框 -> 写入 YoloGateBuffer（绝不阻塞 80Hz）
```

### 门控降级规则（已在 `RlVisionFrontend::process_frame` 实现）
1. `yolo_gate.enabled == false`（默认）：纯传统检测 + 卡尔曼 ROI，向后兼容。
2. `yolo_gate.enabled == true` 且快照新鲜（`age <= max_age_s`，默认 `0.15s`）：仅在扩展后的 YOLO 合法框内搜绿灯，彻底拒绝视野外大面积假绿灯。
3. 快照超时（`age > max_age_s`）：
   - 若卡尔曼已锁定且 `allow_tracker_fallback_when_stale == true`：退回严格卡尔曼 ROI，不回退全图扫描；
   - 若尚未锁定且 `require_yolo_for_acquire == true`：禁止无 YOLO 确认的误捕获。

---

## 三、与上游仿真 RL 环境的精确对齐说明（切勿擅自改动符号或量纲）

| 观测字段 | 公式（对应 `dart_rl_env.py` / `outer_loop_env.py`） | 丢帧行为 |
| :--- | :--- | :--- |
| `detected` | 有效检测 `1.0`，丢帧/门限拒收 `0.0` | `0.0` |
| `dx` | `clamp((u - cx) / (0.5 * W), -1.5, 1.5)` | 保持上次有效值 |
| `dy` | `clamp((cy - v) / (0.5 * H), -1.5, 1.5)`（图像上方为正） | 保持上次有效值 |
| `vdx, vdy` | `clamp(d(dx,dy)/dt, -5.0, 5.0) / 5.0` | 归 `0.0` |
| `r_norm` | `clamp(r_px / 120.0, 0.0, 1.0)` | 保持上次有效值 |
| `age_norm` | `clamp((t_now - t_last_valid) / 0.5, 0.0, 1.0)` | 未捕获前恒为 `1.0` |
| `v_launch_norm` | `clamp((v_launch_int - 18.63) / 3.0, -3.0, 3.0)`（滑轨期对 `-accel_z` 积分） | — |
| `drag_decel_ema` | 自由飞行期 `0.88 * prev + 0.12 * clamp(accel_z / 5.0, -3.0, 5.0)` | — |
| `lam_dot_x/y` | `0.55 * prev + 0.45 * clamp(cam_s * vd + sign * gyro, -3.0, 3.0)` | 乘 `0.85` 衰减 |
| `vis_mem_*` | 全程持久化最近一次有效 `dx, dy, r_norm` 及 `vis_seen_ever` | 永久保持 |
| Actor 第 20 维 | Stage 2 v2 必须置 `0.0f`（屏蔽绝对时间，强制闭环） | — |

> **注意**：`invert_180` 默认 `true`（与仿真飞船倒挂滑轨定义一致）。如实机相机正装/倒装方向改变，需核对 `gyro_sign_x / gyro_sign_y` 及图像上下左右符号。

---

## 四、待接手完成的板端事项（TODO）

1. **采集实拍数据集（优先）**
   - 使用 `tools/dataset_recorder_maix.py`（或 `dataset_recorder_v4l2.cpp`）以 `3000us` 曝光录制 `base_walk`（3m~27m 正样本，约 300~500 张）和 `negative`（无基地赛场灯光/反光负样本，约 200 张）。
   - 如使用旧版 `fly_LicheeRV` 录像，**务必设置 `osd=0`**。
2. **训练与量化双类 YOLO（`0: base`, `1: green_light`）**
   - 推荐 **YOLOv5n / YOLOv8n**，输入 `320×320` 或 `384×256`（导出 ONNX 时剥离 NMS 后处理）；
   - 使用 **TPU-MLIR** 转 INT8 `.cvimodel`（校准集用 GC4653 实拍帧，输出头可设 BF16 混合精度防小目标掉点）。
3. **实现 SG2002 `IYoloRunner` 子类（`CviYoloRunner`）**
   - 继承 `rl_vision::IYoloRunner`，调用 `cviruntime` / `cvi_tdl` 跑 `.cvimodel`，用 `map_yolo_box_to_camera(...)` 映射回 `1280×720` 坐标并写入 `YoloGateSnapshot`，挂入 `AsyncYoloWorker` 即可。
4. **对接板端主循环与 RL 策略推理**
   - 将 VI/VPSS Ch0 NV21 帧零拷贝封装为 `ImageView` 喂给 `RlVisionFrontend::process_frame()`；
   - 接收 STM32 `/dev/ttyS1` 上传的 IMU 数据，50Hz 调用 `update_outer_memory()` + `build_actor_frame_22()`；
   - 将训练好的 `best_outer_loop.pt` + `best_inner_loop.pt` 权重导出为纯 C++ MLP 推理函数，输出 4 路尾板舵角经 UART 下发 STM32。

---

## 五、编译与验证命令

### 本机测试（Windows MSYS2 / Linux）
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/test_rl_vision
./build/nano_rl_vision_demo
```

### LicheeRV Nano (RISC-V 64) 交叉编译
```bash
cmake -S . -B build_riscv \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=riscv64-unknown-linux-musl-g++ \
  -DCMAKE_CXX_FLAGS="-O3 -march=rv64gc -mabi=lp64d"
cmake --build build_riscv
```
