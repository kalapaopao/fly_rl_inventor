# LicheeRV Nano 数据集采集录像工具

用于直接在 LicheeRV Nano（GC4653）上采集 **干净无 OSD、锁定 3ms 曝光、与实机同分布** 的 YOLO 训练与 INT8 量化校准数据集。

## 工具选择

1. **MaixOS / MaixPy 系统（推荐，直接走 SG2002 硬件 ISP 与 JPEG 编码）**：
   使用 [dataset_recorder_maix.py](dataset_recorder_maix.py)：
   ```bash
   # 1. 绕基地 3m~27m 走动拍摄正样本（每秒抽存 5 张，锁定 3000us 曝光，居中裁剪 1088x720）
   python3 dataset_recorder_maix.py --tag base_walk --duration 60 --save-hz 5 --exposure-us 3000 --crop-width 1088

   # 2. 对着无基地的场地灯光/反光/大屏拍摄纯负样本（大幅降低误检）
   python3 dataset_recorder_maix.py --tag negative --duration 30 --save-hz 4 --exposure-us 3000 --crop-width 1088
   ```

2. **标准 Linux V4L2 系统（零依赖 C++17，可直接交叉编译）**：
   使用 [dataset_recorder_v4l2.cpp](dataset_recorder_v4l2.cpp)：
   ```bash
   riscv64-unknown-linux-musl-g++ -std=c++17 -O2 -Wall -Wextra \
       rl_vision/tools/dataset_recorder_v4l2.cpp -o dataset_recorder_v4l2

   ./dataset_recorder_v4l2 --dev /dev/video0 --out ./dataset_raw --tag base_walk \
       --width 1280 --height 720 --fps 30 --exposure-us 3000 --save-every 6 --duration 60
   ```

3. **如果你直接用板上原有的 `fly_LicheeRV` 录像**：
   务必把启动参数里的 **`osd=0`** 关掉（不要用 `osd=1`），否则画在图上的黄色检测框和文字会污染 YOLO 训练集！

## 拍摄建议
- **距离覆盖**：远段（15~27m）拍 50%、中段（6~15m）拍 35%、近段（2.5~6m）拍 15%；
- **姿态覆盖**：边走边轻微左右摆动、抬头低头、歪着拿机身模拟 `±30°` 滚转角；
- **纯负样本**：务必单独录一段 `negative`（不含基地，专门扫过场地顶灯、LED 大屏、绿色反光物体）。
