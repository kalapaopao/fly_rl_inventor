# 独立刚体物理实验台架

仅验证通用刚体平移、受力、落地接触、参数随机化和IMU记录，不加载基地目标、
飞船模型、相机识别、瞄准、制导、真实执行器或强化学习。
没有为飞船计算或设置落点速度，没有自动停靠或吸附逻辑。

## 参数关系

两种互斥模式：

- `initial_velocity`：仅设置初始速度，外部施力和施力时间均归零。
- `force_pulse`：从静止开始，在质心施加世界坐标恒力，持续有限时间后撤去。

独立输入为质量、方向，以及当前模式的速度或力与作用时间。
外力加速度为`a_external=F/m`，外力冲量为`J=F*duration`，
外力产生的速度增量为`delta_v_external=J/m`。
实际世界加速度还包含重力和接触约束；着地时不能继续用F/m解释全部加速度。
IMU测比力，不能把自由落体的IMU零值解释成没有世界加速度。
没有独立随机化加速度，也不将初速度随机化叠加到施力模式。

默认示例：0.25kg、1N、0.1s，外力贡献0.4m/s速度增量。
这些值仅为通用台架演示，不是实机参数或飞船弹射建议。
到达某位置不会自动速度归零；停住需要通过接触、摩擦、阻尼等耗散能量，
并且要验证姿态稳定性。本阶段不处理目标停靠问题。

## 启动

在WSL中进入`/mnt/e/study/rl_LicheeRV_nano`：

```bash
# 初速度实验：三维窗口、物理参数面板和六轴IMU曲线
~/.venvs/licheerv-sim/bin/python -B physics_bench.py --mode initial_velocity --viewer --plot

# 有限时间施力：开启随机化并设置种子
~/.venvs/licheerv-sim/bin/python -B physics_bench.py --mode force_pulse --randomize --seed 42 --viewer --plot

# 无窗口批量记录
~/.venvs/licheerv-sim/bin/python -B physics_bench.py --mode force_pulse --no-randomize --seconds 2

# 回放既有记录：替换为程序打印的实际实验目录
~/.venvs/licheerv-sim/bin/python -B physics_bench.py --replay runs/physics_force_pulse_实际时间

# 解析运动、复现及文件一致性验收
~/.venvs/licheerv-sim/bin/python -B physics_bench_check.py
```

窗口可提前关闭，记录状态为`stopped`；完整时长结束则为`complete`，
运行异常写入`failed`和错误消息。终端打印独立实验目录。
图形更新与物理采样使用不同节奏；桌面渲染速度不是IMU采样率保证。
回放显示已有曲线，读到末尾保留窗口，不重新仿真或重写历史记录。

## 配置

集中配置`physics_parameters.json`；程序逻辑在`physics_parameters.py`。

| 配置 | 单位与含义 |
|---|---|
| mass_kg | kg，正值；同步进入MuJoCo质量和惯量计算 |
| initial_speed_m_s | m/s，非负，初速度模式有效 |
| force_N | N，非负，施力模式有效 |
| force_duration_s | s，正值，施力模式有效 |
| direction_world | 世界系方向向量，程序归一化；可用负分量改变方向 |
| initial_position_m | 世界坐标m，默认(0,0,1)，避免初始穿入桌面 |
| gravity_m_s2 | 世界系重力m/s²，默认(0,0,-9.81) |
| timestep_s | s，默认0.001，当前范围(0,0.002] |
| seconds | 实验时长s，默认2；实际终点为向下取整的物理步 |
| randomization_enabled | 独立物理参数随机化开关 |
| seed | 非负整数，参数和传感器噪声的复现基准 |

质量、初速度、力、时间分别包含`value`和`range:[min,max]`。
关闭随机化使用value；开启则对当前模式有效输入做均匀采样。
不同参数使用不同种子流，避免改一个参数的范围干扰其他参数序列。
未启用模式的参数在解析参数结果中归零，配置原值仍保留在快照中。
作用时间量化为整数物理步，保存requested与实际duration，误差最多半步。
其余方向、位置和重力是固定实验输入，不在本阶段随机化。

IMU复用`imu_config.json`，噪声、量程和量化保持既有实现。
仅在本台架内将IMU安装位置覆盖为测试刚体质心、姿态零、噪声种子改为实验种子；
覆盖后的配置保存在run.json，原IMU文件和飞船安装位不改。
默认质心施力且无初始自转，空中陀螺读数约零是预期；碰撞后可以出现转动。
未实现气动阻力、温湿度影响、推进器、真实弹射器、传感器温漂或标定。

## 模型、复用和数据

复用`mujoco_desktop_scene.build_scene_xml()`的桌面背景，在新生成的实验XML中
移除单轴转台及其执行器，加入一个自由刚体小盒子，开启桌面接触。
原桌面生成器源码不改。测试刚体尺寸为80×60×40mm，惯量由几何和采样质量生成。
不是飞船的质量、外形和惯量等价模型。
复用`unique_run_dir()`、`add_imu()`、`ImuSampler`和`imu_bench.Plot`。
CSV/JSONL写出采用现有字段约定，在独立程序中添加刚体状态字段，未重构已有采集器。

每回合新建`runs/physics_模式_时间/`，重名自动添加后缀，保存：

- scene.xml：实际实验MJCF。
- run.json：配置、采样结果、参数单位、派生量、IMU覆盖配置、CLI参数、
  UTC创建时间、运行状态、Python/numpy/MuJoCo/平台版本与源码SHA256。
- samples.csv、samples.jsonl：同步运动状态和IMU真值/测量值。

| 记录字段 | 含义 |
|---|---|
| frame_id / sim_time_s / scheduled_time_s | IMU编号、实际与计划采样时间，秒 |
| truth_position_world_m | 世界系XYZ，m |
| truth_velocity_world_m_s | 世界系XYZ平移速度，m/s |
| truth_acceleration_world_m_s2 | 解算器实际世界系XYZ加速度，m/s²，含接触 |
| external_force_world_N | 本时刻外部施力，世界系N，作用于质心 |
| external_acceleration_world_m_s2 | 当前外力除以质量，世界系m/s² |
| expected_free_acceleration_world_m_s2 | F/m+重力；有接触时不代表实际值 |
| force_active / contacts / mass_kg | 力是否生效、接触点数、质量kg |
| truth_accel_x/y/z | 理想IMU比力，局部系，m/s² |
| measured_accel_x/y/z | 模拟IMU测量比力，局部系，m/s² |
| truth_gyro_x/y/z / measured_gyro_x/y/z | 理想/测量角速度，局部系，rad/s |
| valid / saturated / skipped_samples | 传感器有效性、量程饱和与漏采数 |
| truth_rotation_world_from_imu | 行优先3×3旋转矩阵 |
| truth_qpos | 自由关节XYZ(m)+wxyz四元数，无量纲 |
| truth_qvel | 世界系平移m/s和MuJoCo局部旋转速度rad/s |

数组在JSONL为数组，在CSV为JSON文本。测量值通过既有偏置、白噪声、截断、
量化链产生，不能与truth字段混用。力撤去时IMU比力在无接触空中约为零，
实际世界加速度仍约为重力。

## 验证结果

`runs/physics_acceptance_20261205_161712/report.json`：16项检查通过。
覆盖恒初速平移、重力解析位置及时间步误差、自由落体零比力、非活动输入归零、
F/m、力作用时IMU比力、质心施力无自转、有限冲量速度增量、脉冲撤去、
质量加倍速度增量减半、落地支撑、种子复现、100个种子的范围/依赖关系、
历史目录不覆盖、CSV/JSONL/时间戳/版本和完整噪声记录复现。
位置解析验收允许隐式/半隐式离散积分产生的1.1mm以内误差，不把积分误差当作零。

实际运行随机施力+三维+两个曲线窗口0.5s，记录101帧（200Hz，含t=0）。
该回合质量0.2588721kg、力0.8263092N、请求时间0.0647541s、实际0.065s；
结果目录`runs/physics_force_pulse_20261205_161738`。
实际回放该记录并保存两个面板到`runs/physics_plot_check/panel_1.png`和`panel_2.png`。
未验证真实设备一致性、长时间性能/内存、Windows/ARM64运行，未运行飞船目标场景回归。
现有WSL已有依赖足够，无依赖安装。git status失败，因为当前目录不是Git仓库；
没有读取Git历史或Git对象。

新增physics_parameters.json、physics_parameters.py、physics_bench.py、
physics_bench_check.py和本文；仅修改README添加入口。
现有飞船、材质、碰撞、相机、IMU源码、通信及强化学习接口均未修改。
所有实验和调试产物集中在runs/physics_*。
README改前备份位于runs/physics_readme_backup/README.md。
回退只需停用新增实验入口，并在检查后续编辑后撤销README入口；
无需恢复模型、配置或历史实验。不要为回退删除已有实验记录。
