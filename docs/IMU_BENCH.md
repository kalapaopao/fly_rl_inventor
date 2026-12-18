# ICM-42688-P 独立台架与通信核查

## 使用范围与规格来源

本模块只做独立传感器试验、记录和回放；不连接串口、设备、控制器或强化学习。
MuJoCo原生accelerometer/gyro给出理想值，测量值由独立误差模型生成。

官方来源：[TDK DS-000347 revision 1.6，2021-06-20](https://product.tdk.cn/system/files/dam/doc/product/sensor/mortion-inertial/imu/data_sheet/ds-000347-icm-42688-p-v1.6.pdf)。
该器件是三轴加速度计加三轴陀螺仪。官方量程为加速度±2/4/8/16g，
角速度±15.625至±2000°/s；标准输出16位，FIFO另支持增强分辨率。
官方典型噪声指标约70µg/√Hz与2.8mdps/√Hz；并非每帧标准差。

仿真默认200Hz、50Hz等效噪声带宽、±16g、±2000°/s。
这些是本次实验选择，不代表实机已配置或已标定。
各轴用70µg/√Hz统一近似；实际轴向差异、温漂、滤波频响、相关噪声、
寄存器/FIFO、通信时序、时钟误差均未仿真。标准差按噪声密度乘带宽平方根，
实现独立白噪声，不等价于真实器件完整数字滤波链。
16位是对称量程近似量化，未实现硬件每档灵敏度表或高分辨率FIFO编码。

## 启动与配置

在WSL进入 `/mnt/e/study/rl_LicheeRV_nano`：

```bash
# 静止支撑刚体，独立曲线窗口与3D窗口
~/.venvs/licheerv-sim/bin/python -B imu_bench.py --mode static --seconds 10 --plot --viewer
# 转台，命令角速度1rad/s，包含起动瞬态
~/.venvs/licheerv-sim/bin/python -B imu_bench.py --mode turntable --rate 1 --seconds 10 --plot --viewer
# 无窗口记录，适合批量实验
~/.venvs/licheerv-sim/bin/python -B imu_bench.py --mode turntable --seconds 5
# 数值及文件验收；先运行上面两种模式各一次
~/.venvs/licheerv-sim/bin/python -B imu_acceptance.py
# 离线回放，把路径替换成程序打印的实际目录
~/.venvs/licheerv-sim/bin/python -B imu_bench.py --replay runs/imu_static_实际时间/samples.jsonl
```

配置文件 `imu_config.json`。位置单位米，姿态RPY为度，采用
`Rz(yaw) @ Ry(pitch) @ Rx(roll)`。台架位置相对turntable，默认(0.06,0,0.24)m，
包含6厘米径向偏心，因此匀速时会测到向心加速度。
采样率支持1..1000整数Hz（软件台架范围，不是硬件ODR完整表），物理步长1ms。
非整除频率最多有约1ms时间量化；实际采样时间与计划时间分别记录。
每回合新建sampler重置噪声种子，保证相同状态序列可复现测量值。

飞船也已添加无质量安装坐标系 `icm42688_mount` 和六轴传感器；默认舱内
`base_link`原点，位置和姿态分别由ship_mount_position_m、ship_mount_rpy_deg配置。
这是依据截图选的可调近似位置，未测定真实PCB位置、轴向或芯片封装朝向。
`ship_install_enabled=false`可单独关闭。既有飞船相机和关节保持不变。
本次没有将IMU数据接入飞行控制，也没有新增飞船飞行数据自动记录入口。

红/绿/蓝三条短轴分别为传感器+X/+Y/+Z，均为右手系，不自动等同实机镖体系。
标记在MuJoCo site group4；若隐藏了该组，需要在查看器重新开启。
实机安装映射未明确，不能将本地XYZ直接当成电控Roll/Pitch/Yaw轴。

## 输出与字段

每次新建 `runs/imu_static_时间/` 或 `runs/imu_turntable_时间/`，重名自动加后缀。
保存scene.xml、run.json、samples.csv、samples.jsonl；不覆盖旧实验。
run.json包含配置快照、参数、Python/MuJoCo/numpy/平台版本、UTC创建时间、
源码SHA256、字段定义、完成/失败状态及样本数。

| 字段 | 含义/单位/坐标系 |
|---|---|
| frame_id | 本回合采样编号，从0开始 |
| sim_time_s / scheduled_time_s | 实际/计划仿真时间，秒 |
| measured_accel_x/y/z | 模拟测量比力，m/s²，IMU局部系 |
| measured_gyro_x/y/z | 模拟测量角速度，rad/s，IMU局部系 |
| truth_accel_x/y/z | 理想比力，m/s²，IMU局部系 |
| truth_gyro_x/y/z | 理想角速度，rad/s，IMU局部系 |
| truth_linear_accel_world_x/y/z | 世界坐标运动加速度，m/s² |
| truth_rotation_world_from_imu | 3×3行优先旋转矩阵，IMU向量转换到世界系 |
| truth_qpos / truth_qvel | MuJoCo状态；当前台架单转轴为rad、rad/s |
| valid / saturated | 有限且未饱和才有效；这是仿真状态，不是实机MCU标志位 |
| skipped_samples | 调用方未及时采样而跳过的计划帧数量 |
| frame / accel_unit / gyro_unit | 坐标系和单位说明 |

JSONL的状态数组是JSON数组；CSV中数组字段使用JSON文本。
世界加速度 = R_world_from_imu × 比力 + gravity。
水平静止支撑时比力约(0,0,+9.81)，世界运动加速度约0；自由落体时比力约0。
gyro不是欧拉角，rad/s转°/s应乘180/π。
传感器链：理想值→常值偏置→可关白噪声→量程截断→可关16位量化。
曲线灰色表示真值、蓝色表示测量值，显示采样时间/编号/有效性/饱和状态。
实时曲线只保留最近1000点，记录文件保留全部；绘图按约20Hz更新，不降低记录采样率。
回放只读取历史JSONL，不重算噪声、不覆盖数据。现有replay_check.py是双相机
PNG校验器，其数据契约不适合六轴数据，故没有修改它。

## 真实飞行数据与通信核查

只读查阅真实飞行数据的frames.csv、health.csv、meta.txt以及另一个项目的
src/uart_frame.h、docs/UART_PROTOCOL_V2_DESIGN.md；未修改这些文件。

视觉→电控：CMD0x01，28字节，21字节载荷，小端浮点、CRC16-CCITT-FALSE；
detected、yaw/pitch（度）、vyaw/vpitch（度/秒）、dist（米，无效为-1）。
角度是视觉瞄准误差，配置有灯上方瞄准点偏移，不能当作飞船绝对姿态。
配置TX频率50Hz；视觉yaw右正、pitch上正。

电控→视觉：CMD0x02，33字节，26字节载荷，协议100Hz；state、flags、
roll/pitch/yaw（度）和gx/gy/gz（度/秒，镖体系）。flags含IMU_VALID、
BIAS_READY、ACC_VALID，但**没有三轴加速度数值**。ACC_VALID不代表串口里有加速度。
姿态来自电控估计，ICM本身直接提供的是六轴测量，不是融合姿态。

本次793行记录跨度13.814287秒，按capture_us计算平均记录频率57.33195Hz，
中位间隔14.5085ms。它不同于health.csv报告的约74.40到72.00FPS，
也不同于协议100Hz；这些分别是记录时序、程序健康统计与协议目标。
记录中mcu_rx_us只有618个不同快照，mcu_age_ms最大19ms，存在重复读取。
meta标记rows_mcu=0且没有独立MCU原始流，无法从这些数据估计传感器原始ODR、
完整六轴白噪声、偏置或时钟准确度。因此本次没有据此自动标定仿真误差参数。

## 验收、已知限制与回退

15项数值/文件检查通过，报告 `runs/imu_acceptance_20261205_150554/report.json`。
覆盖静止1g、零角速、200Hz时间戳/编号、无噪声一致性、转台rad/s、
偏心向心加速度、90°坐标变换、自由落体、种子复现、饱和无效、
飞船传感器及质量/自由度保持、两种模式CSV/JSONL一致性。
静止1秒记录201帧（含t=0），转台2秒401帧。
实际执行了1秒同时开启3D和六轴曲线窗口的运行；8帧离线回放运行成功并保存曲线。

首次静止测试失败：MuJoCo完全world-fixed body的accelerometer返回0。
修正为保留转台刚体并使用等式约束锁轴，再验证静止1g。
第一次错误实验仍保留在imu_static_20261205_150356，勿作为正确静止数据使用。
正确复测目录含imu_static_20261205_150554。
转台起动可能有明显切向瞬态，匀速向心检查使用设置好的解析初始角速状态，
不能用起动第一帧去验收匀速值。

未进行实物传感器标定、Windows/ARM64实际运行、长时间性能/内存压测、
真实飞行闭环或完整飞船飞行回归。绘图依赖当前WSL已有matplotlib，未安装新依赖。
当前目录无Git仓库，git status失败；未读取Git历史。

新增：imu_config.json、imu_sensor.py、imu_bench.py、imu_acceptance.py和本文。
修改：dart_base_scene.py（生成飞船IMU及传感器节点保留）、README.md（入口链接）。
没有删除/移动文件，也没有改动现有桌面台架与相机回放接口。
新增产物集中在runs/imu_*，含实验、验收和曲线截图；无其他目录清理。
飞船集成前备份在runs/imu_integration_backup/dart_base_scene.py。
回退时先检查后续编辑，再恢复该备份、撤销README入口，停用新增IMU脚本；
不要盲目覆盖后续修改。既有历史数据无需恢复或删除。
