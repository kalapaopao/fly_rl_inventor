# 统一随机化、温和天气与实时参数面板

> 查看器后续已分离约60Hz目标状态同步与10Hz面板刷新，固定总览也不再
> 随发射点重新居中。实测频率、卡顿原因和位置随机性核对见
> [VIEWER_SMOOTHNESS.md](VIEWER_SMOOTHNESS.md)。旧测试数字保留作历史记录。

## 入口与按键

当前试飞唯一的随机化编辑入口为项目根目录`simulation_randomization.json`。
原position_randomization.json、rail_randomization.json、flight_environment.json、
imu_config.json、front_camera.json保留供旧模块兼容；当前试飞的对应随机项
由统一配置覆盖。质量/惯量、气动形状和系数不是随机量，仍在原物理模型配置中。

```bash
# 每次新启动抽新的实际种子，并在面板/日志中显示
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer

# 固定复现
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer --seed 42
```

空格发射，R或Reset回到相同初始条件，空格再发；1全景、2跟随、3原生前视。
**P显示/隐藏实时参数面板；H显示/隐藏辅助线与IMU坐标轴。**
H和P独立，不修改物理状态。前视模式自动隐藏辅助线，回到外部视角恢复H状态。
MuJoCo不会自动把本项目的温湿度/随机化选项做成原生控件；这里用其
set_texts接口添加只读实时面板，仍显示在实际MuJoCo窗口中，不是概念示意图。
面板与user_scn线条不进入FrontCamera的离屏传感器图像。
3仅切换查看器理想相机；保存处理后的GC4653帧仍需--camera，可能拖慢运行。

面板是实时查看，不是飞行中编辑参数的控件。修改JSON后重启生效，
避免试飞过程中突然改变温度、初始位置或重新抽样。Reset不重采样，
便于同条件重复；想新条件请重启或指定另一种子。未添加在线制导。

## 共有多少个随机量

默认共有**16个独立场景/天气随机标量输入**：

| 类别 | 数量 | 项目 | 当前范围 |
|---|---:|---|---|
| 初始位置/姿态 |5|半径、扇区角、高度、Pitch偏移、Yaw偏移|23~27m、±50°、0.3~1m、±10°、±10°|
| 天气 |5|温度、相对湿度、气压、平均风速、水平风向|18~28℃、40~65%、100000~102000Pa、0~0.6m/s、0~360°|
| 风模型内部参数 |6|XYZ各一个频率和初相|0.1~0.4Hz、0~2πrad|

其中前10个是直接的场景/天气量；后6个描述平滑风变化，不是额外六种天气。
面板和random_parameters.json都显示实际开启数量；关闭某类随机化、关闭空气、
或把一个范围固定为单值后，计数相应减少。表中16不是永久写死的“有效数量”。

另有IMU三轴加速度和三轴角速度的每采样测量噪声，共6个噪声通道，
与16个启动环境输入分开统计。每个采样都会产生新测量噪声，不能解释成
启动只抽6次。面板显示meas-truth最新差值，包含噪声、配置偏置和量化影响，
不是单独的白噪声原始抽样值。角速度误差面板用度/秒，原始文件仍rad/s。

相机另有4类可选随机接口：每回合FPS区间、逐帧时间间隔抖动、丢帧、RGB
像素噪声。默认全部关闭，且未--camera时显示not recording。像素噪声会
对很多像素分别抽样，不把它们错误统计成固定的3个环境标量。

以下是派生量，不重复计算：发射XY由半径/扇区角生成；空气密度和黏度由
天气计算；瞬时风XYZ由平均风和波动模型生成。初速度16m/s、质量、初始
角速度0、固定舵机中立偏置、固定噪声偏置都不属于当前环境随机量。

## 文件中的配置位置

- seed：null每次新启动抽一个实际32位种子；整数则固定；CLI --seed优先。
- display：state_sync_hz默认60、panel_hz默认10，控制显示，不属于随机量；
  面板显示实际State sync频率，该值不等于显卡呈现FPS。
- position：水平环形扇区、show_region、高度height.enabled/min_m/max_m。
  统一配置启用高度随机化且使用滑轨时，高度指右侧高撑杆从底框中心线到上端连接点的竖直高度。回放的 `support H` 显示此值，`muzzle H` 显示机身离轨参考点高度。无滑轨和旧版回放保留各自原有的高度基准。按面积均匀采样整个连续区域。
- attitude：randomize_on_start和pitch/yaw的center_deg、half_range_deg。
  保留向上Pitch；仅Yaw水平基准朝绿灯，不是把整根轴直接瞄准低处灯。
- weather：温度、相对湿度、气压、平均风、风波动及开关。
- imu_noise：六轴噪声密度、噪声带宽、偏置与量化选项。
- camera_randomization：capture_fps、fps_range、interval_jitter_fraction、
  drop_probability、noise_std_rgb；分辨率/内参/安装位仍在front_camera.json。

位置、姿态和天气子配置也可指定种子，null时继承实际root seed。位置/高度、
天气各量、IMU与相机使用独立随机流；改相机噪声不会重新抽发射位置。
统一入口下IMU/相机的派生种子记录在random_parameters.json。

显式--environment-config会覆盖统一文件的weather段；--no-environment
关闭天气模型，改用flight_aerodynamics.json原常量；--no-aero关闭空气力。
这些覆盖均记录到实际配置快照和面板有效数量。
--legacy-randomization恢复读取旧分散文件；该模式未指定--seed时沿用42。
旧脚本API没有被强制迁移；原dart_base_scene.py预览和独立桌面台架继续兼容
原配置，使用新面板请运行上述ship_launch_trial.py入口。

## 天气如何影响物理

每次启动采样一次温度、相对湿度和气压，在该次短实验中保持不变。
按湿空气理想气体混合关系：

```
T_K = T_C + 273.15
e_sat = 611.21 * exp((18.678 - T_C/234.5) * T_C/(257.14+T_C))  # Pa
e = RH/100 * e_sat
rho = (p-e)/(287.05*T_K) + e/(461.495*T_K)                 # kg/m³
mu = 1.716e-5*(T_K/273)^1.5*(273+111)/(T_K+111)             # Pa·s
```

饱和水汽压采用Buck形式；黏度采用干空气Sutherland近似。湿度对黏度的
混合修正尚未实现，未假装温湿度会改变实机电子器件噪声参数。
同温同压下湿度增加会使密度略降；温度和气压对密度的影响也在数值测试中验证。

参考一手资料：
- [NCAR水汽压公式](https://www.eol.ucar.edu/data-software/conventions-and-standards/water-vapor-pressure-formulations)
- [NASA Sutherland形式](https://www.grc.nasa.gov/WWW/winddocs/user/keywords/viscosity.html)
- [COMSOL空气常数与适用边界](https://doc.comsol.com/6.3/doc/com.comsol.help.cfd/cfd_ug_fluidflow_high_mach.08.43.html)

风为世界坐标下“吹向”的速度（不是气象来向），+Z向上。平均风水平，
XYZ波动幅度各为0.10/0.10/0.03m/s，使用有界正弦过程，不是白噪声冲击：
wind(t)=mean + amplitude*sin(2π*frequency*t+phase)。
平均风0~0.6m/s加波动的解析上界小于0.745m/s，配置总上限1m/s。
若用户设置的平均风加波动上界超过总上限，直接报配置错误，不悄悄裁剪力矩。
本模型是平滑轻风近似，不是有实测频谱的湍流模型或CFD流场。

密度、黏度和风写入MuJoCo option，作用于已有7个气动代理；没有向刚体
额外添加随机力/随机旋转。空间上使用均匀环境，短程高度变化不单独拟合
温压垂直剖面。没有添加雨雪、浓雾、结冰或恶劣风。没有改重力、质量、
惯量、中立解算和尾板关节，没有更改可见模型。

要固定天气，设置weather.randomization_enabled=false并修改各value；
如还要完全恒定风，同时设置weather.wind.gust.enabled=false。
天气完全关闭时不会覆盖旧气动常量。原气动系数仍未通过实机标定，
加天气不等于已经完成实机等效，保留真实性审计的NOT_VALIDATED结论。

## 实时显示与数据文件

P面板约10Hz更新：各输入范围、本次值、实际种子、有效计数、风频率/初相、
当前风XYZ、密度/黏度、IMU最新误差及相机采集状态。主体运动和空气作用
仍按1ms物理步求解；IMU仍200Hz，面板不会替代或污染传感器数据。

每次发射独立runs/ship_launch_trial_*目录：
- random_parameters.json：全部随机选项、范围、启动值、有效计数、实际种子。
- live_parameters.json：约10Hz原子替换更新的当前快照，供后续自写面板读取；
  包含仿真时间、风、密度/黏度、IMU最新误差与相机采样FPS。结束后停在最后值。
- run.json：环境和统一配置快照、实际参数、公式来源和软件来源哈希。
- samples.csv/jsonl：追加每采样环境温湿压、实际密度/黏度、风和应用状态，
  原真实状态和IMU真值/测量值字段保持。
- camera_frames.jsonl：启用--camera后记录实际采样FPS、帧时间和丢帧等。

READY未发射时只显示，不新建实验目录。Reset复用该场景条件，不覆盖上次记录。
实时JSON包含采样时刻：IMU采样200Hz、快照10Hz，最新误差不能解释成更高频数据。

## 验证结果

环境7组检查通过：runs/environment_check_20261205_202310/results.json。
包含标准空气数量级、T/RH/P趋势、非法输入、1000种子范围及风解析上界、
10001时刻连续风和种子复现、同种子轨迹逐元素相等、关闭环境不改option、
seed0和7完整10秒落地且无警告。图environment.png显示风与密度变化。

统一配置6组检查通过：runs/randomization_check_20261205_203438/results.json。
默认场景采样与原文件一致；16=5+5+6且派生量不重复计数；CLI/文件种子优先级
与独立传感器流；单文件高度/Pitch/温度修改确实进入生成逻辑；相机20~30FPS
区间覆盖与复现；辅助线绘制不改变qpos。

原生窗口202327实测H开/关、3前视清洁、2回外部恢复线状态并完整10秒。
统一面板实际截图在runs/randomization_panel_backup/native_panel.png，已目视检查
无文字截断。203138实际原生窗口完整10秒，现实10.0071秒、0.9993x、2001条记录、
无物理警告；记录的每行风与存储频率/初相公式在1e-14内一致。
P隐藏已通过真实键盘及截图验证；恢复显示以及H状态额外通过模拟查看器输入路由
验证（toggle_checks.json），不把模拟路由冒称为原生点击。用户交互期间一次
恢复P的自动输入被工具拦截，已刷新观察并停止争用，没有操纵其他应用。

203345相机回归11条IMU+5帧RGB；203401不固定种子短回归得到另一实际种子。
203803最终快照字段回归同样11条IMU+5帧RGB，无警告。短实验只验采集，
不是落地测试。另有legacy配置+关闭环境的短运行回归；完整旧入口未重新跑全量。
204234验证不足100ms的短实验结束也刷新最终快照，JSON及最新IMU时间均为0.03s。

```bash
~/.venvs/licheerv-sim/bin/python -B flight_environment_check.py
~/.venvs/licheerv-sim/bin/python -B randomization_check.py
```

## 修改与回退

修改：ship_launch_trial.py、launch_session.py（天气、统一入口、记录、H/P面板）；
launcher_position.py、rail_pitch.py（兼容从内存配置读取）；imu_sensor.py、
front_camera.py（保留旧调用并支持随机选项覆盖）；README.md（入口说明）。
新增：flight_environment.py/json、flight_environment_check.py、trial_overlays.py、
simulation_randomization.py/json、randomization_panel.py、randomization_check.py、本文。
没有删除、移动或重命名原有文件，没有安装依赖或改系统、真实设备或Git。

实际执行备份、局部补丁、JSON写入、Python AST检查、上述验证及短/完整试飞、
原生查看器包装测试、computer-use查看/截图与P键、内容diff核对。首次一份
多文件补丁因同一路径出现两次被apply_patch拒绝，无任何应用；已合并后成功。
未发生物理求解失败。另一次文档补丁因定位文字不完整被拒绝，未改变文件，
已用完整上下文更新。末次Windows辅助读取脚本默认GBK导致UTF-8中文JSON
解码失败，显式encoding='utf-8'后核验通过；WSL运行与保存文件未受影响。
native_panel.png是真实截图，不是生成式图片；JSON文件均应按UTF-8读取。

种子默认行为明确改变：旧默认42，现在统一文件seed=null时每次新启动抽样；
指定--seed 42仍复现。旧函数调用/旧配置保持兼容，新增参数均可选。
CSV/JSONL字段和run元数据为追加；固定列数的外部读取器需改成按列名读取。
环境更新与快照在原仿真线程内，未引入共享数据线程；性能实测仅限本机WSL，
Windows原生/ARM64和长期压力未测。相机录PNG仍可能低于实时。

回退当前合并需求：先对照内容diff确认没有后续改动，将runs/environment_backup
内ship_launch_trial.py、launch_session.py、README.md恢复到原位置；再将
runs/randomization_panel_backup内launcher_position.py、rail_pitch.py、imu_sensor.py、
front_camera.py恢复原位置。停用新增模块/统一配置即可，实验数据无需删除。
只想旧配置模式可用--legacy-randomization；再加--no-environment可用旧气动常量。
此回退保留此前中立位、纯灰地面和0.3~1m高度修改。

## 弹射初速度

统一配置 launch_speed：randomization_enabled 开关、value_m_s 固定速度、range_m_s 随机上下限，单位均为 m/s。当前默认随机范围 [15,17]，固定值16。编辑器中展开“弹射初速度（m/s）”，双击值修改，校验并保存后重新启动试飞生效。P 面板显示 Launch speed 范围与实际值。

每次新启动使用独立种子流采样一次；同种子可复现，Reset/R 重复同一条件。--speed 显式覆盖采样；--legacy-randomization 和旧配置缺少此项时保留固定16 m/s。只赋初速度，不另加弹射力。环境随机量增加1个，默认17个。实验 run.json 与 random_parameters.json、live_parameters.json 记录实际值。
