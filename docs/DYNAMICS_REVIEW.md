# 基础动力学诊断与15～17m/s速度对照

## 当前结论

四个尾部活动板块是机械关节，后续用途是通过其与空气的作用改变姿态和运动。
本次不预设控制方式，不实现目标控制或强化学习，只诊断现状、验证独立物理现象、
补齐观测。未把独立实验的示例流体参数应用到飞船。

| 检查项 | 已确认 | 依据/限制 |
|---|---|---|
| 自由飞行根部 | 6自由度，加4个尾板共nv=10、nq=11；无等式锁定 | trial_free为freejoint；根部重力补偿为0 |
| 原默认预览 | 仍挂在yaw/pitch支架上 | 这是姿态预览，不是自由飞行入口 |
| 空中保持姿态 | 初始角速度0，无气动力矩，四个尾板目标角保持0 | 不存在每帧强行把根部姿态恢复的代码 |
| 重力 | 世界向下9.81m/s²，实际作用已验证 | 改变平移速度，不自动将机头朝下 |
| 机头轴 | 当前几何/相机沿机身局部-Z | 出射速度沿该轴；不是导出元数据宣称的+X |
| 旧发射路径 | apply_launch_state仍按+X初始化 | 旧--fire不能作为本次正确坐标系入口，未在本次改动它 |
| 质量 | 主体0.2092kg，四片各0.0023kg，总0.2184kg | 与导出XML/URDF一致，但没有独立称重依据 |
| 质心/惯量 | 导出文件显式给定；非零质量body均正惯量且满足三角不等式 | 数学有效不等于真实质量分布准确 |
| 惯量来源 | user_model.json记载source=geometry、quality=exact_mesh | 同时记载输入mass后反推密度，不能理解为实测材料密度 |
| 关节 | 4个hinge，范围±1.57rad；各自局部Z轴 | 空间轴不同，不能直接把某一片指定为roll/pitch轴 |
| 关节阻尼 | 关节damping/armature均0 | 舵机位置执行器另含kv阻尼 |
| 舵机 | kp0.5、kv0.04，目标角±1.57rad，关节执行力矩限幅±10Nm | 导出报告明确为初始仿真增益；不是实机标定参数 |
| 碰撞 | 794个分件网格碰撞体，另有794个非碰撞显示几何 | 分件网格按凸体接触，不等于整个CAD精确凹面接触 |
| 接触属性 | friction=(1,.005,.0001)，solref=(.02,1) | 临时/默认参数，没有实测接触辨识 |
| 空气 | density=0、viscosity=0 | 当前飞船没有空气作用，尾板转动不能被当成已具备气动效果 |
| 船头缓冲 | 关节列表只有根部和四尾板 | 没有缓冲行程、弹簧/阻尼；机械外形不是动态缓冲模型 |
| 时间步与稳定性 | 默认1ms；本次三个速度到首次接触无警告 | 旧碰撞后长时运行有arena不足/穿地，仍未解决 |

freejoint的jnt_range=(0,0)没有限位含义，应结合类型和limited=false理解。
原台架与模型源码没有进行无关重构。没有更改任何网格、碰撞、质量、惯量或舵机参数。

## MuJoCo能力边界

原生刚体求解支持六自由度、惯量、关节、执行器、外力/力矩、约束与接触。
导入CAD不会自动提供可信的材料分布、执行器响应、接触摩擦、空气动力系数或阵风。

官方提供基于惯量和基于椭球的两种简化流体模型，不计算完整流场状态：
[Fluid forces](https://mujoco.readthedocs.io/en/stable/computation/fluid.html)。
geom的fluidshape=ellipsoid及五项fluidcoef用于近似流体力和力矩：
[XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom-fluidshape)。
这些能力可以用于轻量实验，但不是CFD，不自动辨识本飞船气动特性。
尤其不能给大量重复的显示/碰撞网格全部开启流体模型，以免重复计算作用面积。
示例椭球、密度1.2kg/m³、黏度1.8e-5Pa·s只是独立实验条件，不是实物标定。

## 独立验证

```bash
~/.venvs/licheerv-sim/bin/python -B dynamics_diagnostics.py
```

生成新的runs/dynamics_diagnostics_*目录，包含ship_audit.json、tests.json、
独立状态JSONL和independent_experiments.png。
最终验收目录：runs/dynamics_diagnostics_20261205_174208，15项全部通过。

- 无角速、无外力矩时，静止和自由落体模型均不自行旋转。
- 初始角速度会改变姿态；外力矩响应符合转动惯量；偏心外力引起旋转。
- 简化流体会降低转动速度。
- 通用活动板块在无空气时也能转动，但内部执行器不产生系统净线动量。
- 有流体时出现外部动量变化。此实验同时包含机身阻力，**不能据此宣称
  已测得尾板独立控制效率或四板控制规律**。
- 时间步减半使重力位移误差和内部动量离散误差下降。
- 校验导出惯量、自由度和RPY记录约定；所有独立实验无引擎警告。

第一次测试因独立实验遗漏compiler angle=radian，±0.4被当作度，导致关节运动
幅度断言失败，已修复。第二次动量绝对误差约2.57e-7kg·m/s，超过初始1e-7门限；
现采用1e-6绝对容差，并新增步长减半误差下降检查，未把离散误差宣称完全为零。
前两次失败目录保留在runs/dynamics_diagnostics_20261205_173840、173859。

## 试飞速度与入口

**仅独立试飞默认速度由25改为16m/s**，原场景LAUNCH_SPEED和旧入口未改。

```bash
# 默认16m/s，空格起飞；1全景、2跟随、3机头相机
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer --seed 42
# 指定15或17观察同一种子条件
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer --seed 42 --speed 15
# 采集RGB，会增加运行耗时；不要求实际墙钟达到80FPS
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --seed 42 --speed 16 --seconds 0.1 --camera
```

位置、仰角和朝向取当前随机配置；没有反算命中速度或修正轨迹。
默认初始角速度仍为0，不强行加入未经校准的晃动或姿态跟踪。
种子42、本次相同起点与姿态的实际结果：

| 初速度 | 最高机身原点高度 | 首次接触时刻 | 接触对象 |
|---|---|---|---|
| 15m/s | 5.864m | 2.036s | 地面 |
| 16m/s | 6.475m | 2.099s | base_lower_support，基地下部粗略碰撞体 |
| 17m/s | 7.126m | 2.275s | 地面 |

全部到首次接触无警告。16m/s不是停机成功或推荐的真实发射参数。
首次接触停止，没有计算碰撞后的缓冲/回弹/稳定停靠。
对照目录runs/speed_review_20261205_174122含summary.json和speed_comparison.png。
原试飞记录为runs/ship_launch_trial_20261205_173908、173943、173948。

## 补齐的数据

新增rigid_state.py提供只读真值快照，不产生控制输出。
trial的samples.csv/JSONL保留既有字段并新增：

| 字段 | 单位/坐标系 |
|---|---|
| position_world_m / com_world_m | 机身原点/主body质心，世界系m；后者不是整机组合质心 |
| velocity_world_m_s / acceleration_world_m_s2 | 机身原点平移，世界系m/s、m/s²，实际加速度包含重力/约束 |
| quaternion_world_wxyz | 机身世界朝向，无量纲，姿态权威记录 |
| rpy_body_xyz_deg | 机身原生XYZ轴，Rz(yaw)Ry(pitch)Rx(roll)，度 |
| rpy_near_singularity | 提示欧拉角奇异；奇异附近应读取四元数 |
| angular_velocity_world_rad_s | 机身角速度，世界系rad/s，不是RPY的逐项导数 |
| joint_names / joint_angles_rad / joint_velocities_rad_s | 四尾板名称、角度rad、角速度rad/s |
| nose_direction_world | 机身局部-Z在世界系的方向 |
| truth_accel/gyro_* | 引擎理想IMU局部系比力m/s²、角速度rad/s |
| measured_accel/gyro_* | 加入误差链后的模拟测量，同单位与局部坐标系 |
| sim_time_s / scheduled_time_s | 实际采样时间/计划时间，仿真秒 |

原生机身RPY**不等于**左上角的发射pitch/yaw：机头局部轴约定不同。
不将IMU噪声注入机身真实状态，也不把真实状态当作传感器测量值。
CSV数组使用JSON文本；关节顺序与joint_names对应。
每次生成state_curves.png，分别查看位置、速度、加速度、RPY、角速度和关节角。
run.json补充字段定义、numpy版本、UTC创建时间、源码SHA256与位置/角度配置快照。

--camera时复用FrontCamera.sample，记录处理后的RGB、裁剪、既有颜色采样和采帧
节奏。camera/*.png及camera_frames.jsonl含独立帧号、仿真采样时间、尺寸和SHA256。
输入没有查看器UI、辅助线或IMU标记；不运行绿色识别器，也不将图像反馈给运动。
原生查看器3是理想相机视图，不等同带内参/裁剪处理后的RGB文件。

真实验证：0.1s记录21条IMU/状态和9张1088×720 RGB图像，全部PNG校验值通过；
目录runs/ship_launch_trial_20261205_174036。
后续默认参数/元数据复测0.05s记录11条状态、5张RGB，速度确认为16m/s；
目录runs/ship_launch_trial_20261205_174216。
CSV/JSONL的RPY数组、四关节字段、速度范数和有限加速度检查通过。
新版实际查看器空格启动、切换机头/跟随和退出完成，0.2s记录41条状态、无警告。
目录runs/ship_launch_trial_20261205_174325。

## 文件、边界和回退

新增rigid_state.py、dynamics_diagnostics.py和本文；修改ship_launch_trial.py及
README入口。未修改飞船模型、原桌面台架、IMU/相机实现、材质、碰撞或执行器。
没有安装依赖、删除/移动文件、Git写入或历史读取；当前目录不是Git仓库。
验证主要在当前WSL MuJoCo3.10进行；Windows/ARM64、长时间性能/内存、真实气动
标定、缓冲碰撞、完整四尾板物理作用均未验证。
所有实验和图片位于runs上述独立目录，无覆盖旧实验记录。
修改前备份在runs/dynamics_review_backup；恢复前检查后续编辑，仅回退trial和
README，再停用新增诊断模块即可；不需要恢复模型资产。
