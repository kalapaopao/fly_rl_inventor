# 飞船简化空气动力：安装、验证与观察

> **2026-12-10 重大升级**：默认空气动力模型已由本页记录的 7 椭球近似升级为 **32 单元 CAD 非线性面元/条带模型（`panel_strip`）**，新增真实外包络机身、X 型后掠固定翼、大攻角失速、动态 25%→50% 压心、机身尾流遮挡与尾板铰链气动反力矩。详见 [NONLINEAR_PANEL_AERODYNAMICS.md](NONLINEAR_PANEL_AERODYNAMICS.md)。如需复现本页旧 7 椭球模型，可传入 `--aero-model ellipsoid`。
>
> 后续已定位并修复本页旧测试中的强滚转：CAD关节零位并非拟合气动代理的
> 中立位。当前默认flow_aligned模式，实际尾板从几何中立位置启动；
> 原因、约4.3°/秒的新滚转结果和兼容开关见[FIN_NEUTRAL_FIX.md](FIN_NEUTRAL_FIX.md)。
> 下文333°/秒等数字保留为初版历史记录，不代表当前默认效果。

## 先说明“初始角速度为零”

初速度描述向前飞多快；角速度描述翻滚、抬头、转向有多快。
初始角速度零表示放手那一刻没有旋转，不表示以后不许旋转。
本次默认仍是[0,0,0]度/秒。之后产生的旋转由引擎的力和力矩积分得到，
没有每帧设置机身姿态、强行朝向速度/目标、写入预设轨迹或添加随机抖动。

均匀重力让运动轨迹弯向地面，不能单独使机头低下来。空气推在机尾等
偏离质心的位置，类似用手推门边，才可能让机身转动。作用点、形状和角度
决定转动方向。外观CAD、质量与初速度不足以确定真实飞行，需要气动校准。

## 启动方式

在WSL项目目录，先关闭旧进程再启动：

```bash
# 默认：简化空气，尾板中立，初始角速度零
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer --seed 42

# 对照：关闭空气，仍保留重力与地面接触
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer --seed 42 --no-aero

# 可选演示：0.4~0.8秒将第一个尾板命令设为10度，之后回中立
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer --seed 42 --fin-demo
```

空格发射，R或Reset回到READY，空格再发。1全景、2近距离跟随、3前视。
面板增加Air开关状态、Tail demo、机头相对地平面的仰角、速度方向仰角和
陀螺仪角速度真值的大小。两种仰角通常不同，不是两个重复的pitch。
角速度面板用度/秒，原IMU记录仍为rad/s，转换为度/秒需乘180/pi。
默认不自动动尾板；--fin-demo只是按时间发舵机命令，不是制导或姿态控制器。

## 配置与数据来源

集中配置：flight_aerodynamics.json，可用--aero-config指定另一个同格式文件。

| 配置 | 单位/意义 | 来源 |
|---|---|---|
|enabled|空气开关|仿真开关|
|air_density_kg_m3|kg/m³，默认1.225|名义参考值，未测当地气象|
|dynamic_viscosity_Pa_s|Pa·s，默认1.81e-5|名义参考值，未测当地气象|
|wind_world_m_s|世界XYZ风速m/s|默认静风，仿真假设|
|fluidcoef|钝阻力、细长阻力、旋转阻力、Kutta升力、Magnus升力5个无量纲系数|MuJoCo默认值，未标定|
|fuselage_center_m / fuselage_half_axes_m|机身局部坐标m，近似椭球|工程近似，不是气动测量|
|fixed_tail_center_m / fixed_tail_half_axes_m|局部坐标m，两个交叉固定尾翼近似|工程近似，不是气动测量|
|initial_angular_velocity_body_deg_s|机身局部XYZ初始角速度，度/秒|默认零，只在发射开始设置|
|fin_angles_deg|四个活动板角度，度|默认四个零，仿真中立不等于实机已标定中立|
|demo|指定单板、角度与起止时间s|人为测试输入，默认关闭|

四个活动板顺序为link_001、link_003、link_004、link_005。各板气动近似
形状通过已有CAD碰撞网格PCA拟合有向包围椭球；拟合中心、半轴、四元数
及来源均记录到run.json的aerodynamics.proxies。拟合中心不保证是真实压力中心。
机身局部-Z是机头、+Z朝机尾；初始角速度使用机身轴，不是世界轴。
本次没有温度/湿度到空气属性的热力学换算，密度和黏度直接配置，不能将
两个名义数值解释成经过实测的一组天气条件。没有从真实飞行记录反演系数。

## 实现与保留范围

使用原生fluidshape=ellipsoid，在机身主体添加机身和两个固定尾翼共3个
气动代理，在四个活动板各添加1个，共7个。代理质量0、碰撞关闭、不可见，
不改变显示模型。原有视觉及碰撞网格不启用fluidshape，避免重复计算空气。
每个飞船body有明确ellipsoid代理后，不再使用该body的惯量盒流体近似。
代理随各自body运动，尾板角度变化会改变代理的朝向和引擎算出的气动力。
不使用Python自写推力、随意力矩或姿态关键帧；空气在引擎每个物理步求解。
开启空气时使用implicitfast积分器、原1ms步长、原重力、质量和惯量。

官方资料：
- https://mujoco.readthedocs.io/en/stable/computation/fluid.html
- https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom-fluidshape

MuJoCo该模型是现象近似，不是CFD，不计算真实局部流场、遮流和复杂失速。
与真实气动系数、实机舵机中立、结构缓冲和材料接触的标定仍未完成。
不保证自动对准绿灯、达到基地或船头先落地；相机没有目标跟踪云台。

## 数值与窗口验收

7组不变量/功能检查及两个额外种子完整落地检查通过：
`runs/aerodynamics_check_20261205_194926/results.json`。

- 质量、质心、惯量及其姿态、关节限位与无空气模型数组相等；nv仍10、neq仍0。
- 原有所有geom位置、旋转、RGBA、碰撞掩码相等；只有7个非接触气动代理启用流体。
- 静风、零运动时，广义被动力为零。
- 单板实际角度-10/0/+10时，引擎广义气动力不同，表明尾板朝向影响物理计算。
  这些是广义力：前三项世界平移N、后三项机身旋转Nm；不是全世界坐标六轴力。
- 密度和黏度均为零时，空中角速度接近零，世界加速度[0,0,-9.81]m/s²。
- 开空气后1ms与0.5ms步长，1.5秒时位置差0.00575m、姿态差0.118°。
- 种子0和7都完成10秒、落地速度近零且无引擎警告。

同一seed42、16m/s、零初始角速度、同一位置和姿态的三组10秒记录：

| 模式 | run目录末尾 | 首次接触(s) | 0~1.8秒最大角速度(°/s) |
|---|---|---:|---:|
|空气关闭，中立板|194837|2.100|约1.5e-10|
|空气开启，中立板|194702|1.919|333.0|
|空气开启，单板10°脉冲|194809|1.910|431.6|

完整目录前缀为runs/ship_launch_trial_20261205_。三组均2001条200Hz记录，
10秒落地停稳，无警告。中立空气模式的机头仰角从38.48°变化为0.5秒12.11°、
1秒-1.31°、1.5秒-45.81°。单板命令10°，实际最大约9.93°。
注意333°/s的滚转较明显，不能称为已复现真实飞船。CAD零位略不对称，
气动近似和默认系数会产生这种运动；下一步需校准中立、压力中心、阻力/升力。
不能仅为观感把这组数字称为真实数据，也不能靠隐藏姿态或改传感器输出解决。

实际原生窗口：195005，10秒仿真耗时10.003708秒，实时倍率0.999629，无物理警告，
自动关窗本轮退出码0。窗口仍接近1倍速。已检查前视渲染：不再一直看天空，
但明显滚转会使地平线旋转，并不保证绿色灯始终可见。

## 图像与复现

`runs/aerodynamics_preview_20261205_195111`包含：
- attitude_comparison.gif：左无空气、右有空气；使用原模型与记录状态渲染。
- comparison.png：轨迹、机头仰角、陀螺仪角速度和实际尾板角度。
- front_camera_sequence.png：真实相机姿态下0/0.5/1/1.5秒图像。
- sources.json：来源目录，图像不是预设姿态动画。

```bash
~/.venvs/licheerv-sim/bin/python -B flight_aerodynamics_check.py
~/.venvs/licheerv-sim/bin/python -B flight_aerodynamics_preview.py \
  --air-run runs/ship_launch_trial_20261205_194702 \
  --vacuum-run runs/ship_launch_trial_20261205_194837 \
  --demo-run runs/ship_launch_trial_20261205_194809
```

本次相机图像用已有FrontCamera.read重放状态出图；195342的0.05秒--camera
回归保存11条IMU和5帧RGB，无警告。194837关闭空气后的全部2001条qpos/qvel
与上一轮191901记录在绝对误差1e-12内相同，保留原无空气动力学。
界面线段/标记不进入该传感器渲染；没有引入识别或控制训练。

## 修改、命令与影响

修改：ship_launch_trial.py（新命令行开关、装载原生空气代理、面板、来源记录）；
launch_session.py（仅发射开始设置初始角速度、按时设置尾板命令、追加观测）；
README.md（链接本说明）。新增：flight_aerodynamics.py/json、
flight_aerodynamics_check.py、flight_aerodynamics_preview.py及本文。
没有删除、移动或重命名原有文件，没有安装依赖或改系统/真实硬件/Git。

只读执行Get-Content、rg、Python读取安装包API docstring；官方资料首次urllib
请求HTTP403，随后官方网页工具读取成功，未将失败当成功。
实际操作包含备份、apply_patch、Python AST检查、上述试飞/独立验证/预览脚本，
以及原生查看器自动发射10秒与相机短回归。PNG/GIF、CSV/JSONL和结果JSON
都在独立runs目录；源文件内容diff和回退副本在runs/aerodynamics_backup。

旧启动方式兼容，新增可选--no-aero、--aero-config、--fin-demo；默认试飞启用空气。
LaunchSession仅增加末尾可选参数，旧调用仍是旧行为；主dart_base_scene.py
预览不启用此空气配置，需用ship_launch_trial.py观察自由飞行。
CSV/JSONL保留原字段并追加nose_elevation_deg、velocity_elevation_deg、
nose_velocity_angle_deg、fin_command_rad、air_enabled；原gyro单位未改变。
前两种角度属于世界竖直方向的仰角，nose_velocity_angle是机头与地速夹角，
有风时不等于迎角。小速度时该夹角为null。旧固定列数读取器未测试，建议按列名读取。
质量和CAD文件保持，性能经本机WSL窗口实测；Linux/Windows原生/ARM64其他环境
未实测，不保证它们也达到1x。现有MuJoCo/numpy/matplotlib/Pillow可用，未加依赖。

## 风险与回退

当前实现足以验证气动力能使姿态和传感器变化，不能替代实测气动标定，
不能把新的落点解释为射程预测。空气开启后的射程会比无空气短；这不是凭空
降低重力或改动发射速度，而是使用该近似空气参数后的结果。尾板作用方向
与舵机正负号仍需要同实机核对，不提供目标制导或闭环控制。

临时恢复原效果用--no-aero。完全撤回本次修改：先对比当前内容，确认没有
后续改动，再将runs/aerodynamics_backup中的ship_launch_trial.py、
launch_session.py和README.md恢复到原位置；停用本次新模块即可。
历史实验不必删除。该回退保留上一轮的实时速度、接触后继续和纯灰地面修复。
