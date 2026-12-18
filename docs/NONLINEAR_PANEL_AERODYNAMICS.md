# 飞船非线性 CAD 面元/条带空气动力模型（`panel_strip`）

> 本文记录将原 7 椭球近似空气模型升级为 **32 单元 CAD 真实外壳与条带叶素非线性气动模型** 的物理建模、CAD 几何提取结果、验收数据、启动开关与回退方式。  
> 原 7 椭球模型保留为兼容模式（`--aero-model ellipsoid` 或配置 `"model_type": "ellipsoid"`），历史实验完全可复现。

---

## 一、核心升级内容（为什么替代原 7 椭球？）

对飞船原始 CAD 网格（`mod/generated_robot-mjcf/robot.xml`）的实测勘查发现：
1. 飞船固定翼面**并不是**旧配置中手填的 `+` 字正交椭圆（`50×25 mm`），而是两片厚度 `2.0 mm`、呈 **X 型布置的后掠三角/梯形主固定翼**（`base_link_visual_780` 与 `base_link_visual_785`，翼展 `±76.8 mm`，单面暴露总面积 **`151.71 cm²`**）。
2. 四片活动尾板（`link_001`、`link_003`、`link_004`、`link_005`）紧贴在四条 X 型固定翼的后缘切口处（每片单面投影面积精确为 **`6.66 cm²`**），且实机转轴位于前缘后方约 `22.4%` 弦长处。
3. 旧 7 椭球模型缺少 **大攻角失速（Stall）**、**动态压心后移（25% → 50% 弦长）**、**机身尾流遮挡** 与 **真实铰链气动反力矩**，容易被强化学习（RL）钻漏洞学出“高频满舵 30°”的假最优动作。

新的 `panel_strip` 模型在 `configure()` 阶段自动从飞船 CAD 视觉网格中通过 **Sutherland-Hodgman 精确多边形裁剪** 提取 **32 个气动单元**，不改动任何质量、质心、惯量、碰撞体或可见外观：

| 气动组件 | 单元数 | CAD 来源与几何参数 | 物理建模要点 |
| :--- | :---: | :--- | :--- |
| **机身外包络段** | 8 | 仅筛选外层结构壳体（剔除内部 PCB/螺丝与外部铰链销），总长 `188.55 mm`，迎风参考面积 `18.42 cm²`，湿面积 `317.69 cm²` | 雷诺数混合层流/湍流表面摩擦阻力 + 轴向压差形阻 + 分段横向绕流阻力 + 轴向滚转粘性阻尼 |
| **固定后掠 X 型翼条带** | 12 (4臂×3段) | `base_link_visual_780/785` 在机身核心 `r ≥ 18 mm` 之外精确裁剪，4 臂单面面积 `37.73 ~ 38.12 cm²` | 小展弦比升力斜率（`CLα=3.10/rad`）、`18°` 后掠翼失速跌落、诱导阻力 + `25%→50%` 弦长压心移动 |
| **四片活动尾板条带** | 12 (4片×3段) | `link_001/003/004/005` 各自局部坐标系内精确裁剪，4 片单面面积均为 `6.660 cm²`，按面积加权求真实翼面中立角 | 小展弦比升力斜率（`CLα=3.35/rad`）、`15°` 失速跌落 + 平板阻力暴增、`25%→50%` 压心后移、**机身尾流折减 + 前翼下洗角 + 真实关节铰链气动负载力矩** |

---

## 二、物理验证曲线与定量结果

自动化专项检查脚本：`tools/checks/nonlinear_aero_check.py`（完整数据目录：`runs/nonlinear_aero_check_20261210_235033/results.json`）。

![非线性失速极曲线、动态压心、铰链反力矩与机身尾流遮挡](images/nonlinear_aero_physics.png)

![真空、旧7椭球与新32单元CAD非线性气动自由滑翔对比](images/flight_model_comparison.png)

### 关键实测指标（全部通过断言）

| 验证项 | 实测结果 | 物理意义 |
| :--- | :--- | :--- |
| **CAD 几何对称性** | 四尾板面积 `[6.66, 6.66, 6.66, 6.66] cm²`；四 X 固定翼臂 `[38.09, 37.77, 38.12, 37.73] cm²` | 精确多边形裁剪还原真实梯形/倒角翼面，无重复计入内部零件 |
| **静风能量被动性（200 组随机 3D 姿态/转速/舵角）** | 最大气动功率 `max(qfrc_passive · qvel) = -0.5415 W ≤ 0` | 数学保证静风下空气绝不凭空向飞船注入能量，全 $360^\circ$ 攻角无奇点 |
| **大攻角失速与升阻比塌陷** | 尾板升力峰值 `CL_max = 0.656 @ 13.0°`，失速后 `22°` 跌至 `0.448`；升阻比 `L/D` 从峰值 `7.90` 跌至 `30°` 时的 `1.64` | 彻底堵死 RL “打满 30° 舵收益最大”的仿真作弊漏洞 |
| **动态压心（CP）后移与铰链吹退力矩** | `5°` 时压心 `25.01%` 弦长 → `28°` 失速后后移至 `50.00%` 弦长；`20 m/s` 下 `10°→25°` 铰链反力矩从 `-0.118 mN·m` 增至 `-0.528 mN·m`（**4.48 倍非线性放大**），方向严格抵抗偏转 | 通过 `mujoco.mj_applyFT` 同时投影到船体 6-DOF 与尾板关节 `qfrc_passive[6:10]` |
| **机身尾流遮挡（Wake Shadowing）** | `0°` 攻角四尾板 `[1.0, 1.0, 1.0, 1.0]`；`+22°` 抬头时背风上尾板（`link_004/005`）动压降至 `0.806 / 0.813`，迎风下尾板保持 `1.0`；`-22°` 低头时对称反转 | 真实复现高攻角下上下尾板舵效不对称与交叉耦合 |
| **中立位滚转抑制（`flow_aligned` vs `cad_zero`）** | 推导中立角 `[-0.8139°, -8.3464°, -3.2646°, +5.1799°]`；空飞轴向滚转峰值从 `~75°/s` 降至 **`~2.0°/s`** | 消除 CAD 导出零位偏角导致的无控自旋 |
| **步长收敛性与 1000Hz 实时吞吐率** | `1ms` vs `0.5ms`（1.5s 飞行）位置差 `3.99 mm`、姿态差 `0.0023°`；`implicitfast` 单次 `mjcb_control -> qfrc_passive` 回调下实测 **`1835.9 Hz`（1.84 倍实时速度）**，纯气动求解仅 `335.5 µs/步` | 满足 1000Hz 实时查看器与后续高频 RL 并行训练需求 |

---

## 三、启动命令与遥测字段

```bash
# 默认启用新 32 单元非线性 CAD 气动模型（panel_strip）
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer --seed 42

# 与旧 7 椭球模型直接对照
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer --seed 42 --aero-model ellipsoid

# 单尾板 10° 开环脉冲演示 / 真空对照
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer --seed 42 --fin-demo
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer --seed 42 --no-aero

# 运行自动化物理与性能验收
~/.venvs/licheerv-sim/bin/python -B tools/checks/nonlinear_aero_check.py
~/.venvs/licheerv-sim/bin/python -B tools/checks/flight_aerodynamics_check.py
```

* 查看器左侧面板新增显示当前气动求解器模式（`Air model: panel_strip / ellipsoid / off`）与真实**空气相对攻角 / 侧滑角**（`AoA / sideslip (air)`）。
* 200Hz 采样文件 `samples.csv` / `samples.jsonl` 新增记录：`aero_model_type`、`airspeed_m_s`、`angle_of_attack_deg`、`sideslip_deg`、`aero_lift_N`、`aero_drag_N`、`aero_L_over_D`、`fin_wake_factors`、`fin_stall_fractions`、`fin_cp_fractions`、`fin_aero_hinge_torque_Nm`。
* 气动几何数据与系数已自包含写入每轮 `scene.xml` 的 `<custom><text name="aero_panel_strip"/>` 中，从历史目录单独重载 `scene.xml` 也能完整复现气动力。

---

## 四、已知物理边界与回退方式

* **仍待实机标定的部分**：虽然几何面积、展弦比、压心位置与中立面对齐均提取自真实 CAD，但升力斜率、失速角（`15° / 18°`）、`cd0`、`cd90` 及尾流折减系数仍是低雷诺数工程估算值，尚未通过风洞或带完整舵角/加速度记录的实机试飞数据做系统辨识；在强化学习阶段建议对这组系数施加 `±20%–30%` 的气动域随机化。
* **回退方式**：
  - 临时切换回旧 7 椭球：加 `--aero-model ellipsoid`，或在 `flight_aerodynamics.json` 中将 `"model_type"` 改为 `"ellipsoid"`；
  - 完全回退代码：先确认无后续修改，再将 `runs/nonlinear_aero_backup/` 下的备份文件恢复至原路径即可。
