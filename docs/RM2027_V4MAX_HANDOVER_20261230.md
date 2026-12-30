# RM2027 飞镖 RL 制导系统交接文档（v4-Max 对称 8 方向小脑 & 双目标精磨版）

> **更新日期**：2026-12-30  
> **适用仓库**：`fly_rl_inventor`（分支 `main`）  
> **环境条件（全量域随机化 `curriculum=1.0, DR=True`）**：1–2 级风（均风 `0~1.2 m/s`、阵风峰值 `2.0 m/s`）、温湿度气压随机（`10~35°C` / `25~85% RH` / `98.5~102.5 kPa`）、落点散布区 `landing_zone.radius_m = 1.2 m`、实机链路延迟 `5~14 ms` + 舵机延迟 `9~12 ms`、相机安装偏角随机 `±0.5°`（俯仰标称 `-5°`）、基地随机滑块 `±28 cm`。

---

## 一、核心代码改动与版本历史（Commit 清单）

| Commit | 修改文件 | 核心改动说明 |
| :--- | :--- | :--- |
| `c292a2c` | `gpu_dart_env.py`, `simulation_randomization.json` | 修复前哨站 `distance_matched` 弹射初速误用基地半径的 Bug（改用发射口到前哨真实水平距离 + `0.55 m/s/m` 斜率）；落点散布半径调整为 `1.2 m`。 |
| `5450c6a` | `train_rm2027_dual_specialist.py` | 教师（Phase A）和学生 PPO（Phase C）新增**未收敛自动加步机制**（仍在涨分时自动 `+80M` 步，最高 `600M`）。 |
| `a970a96` | `inner_loop_env.py`, `outer_loop_env.py`, `train_rm2027_dual_specialist.py` | 1. 升级 **v4-Max 对称 8 方向小脑**环境（强制左右镜像配对采样 `half = n // 2`、极坐标圆盘包络 `r ≤ 6.8`、纯正方向高过载加练、黄金滚转档位 `0.85/0.30`、`--batch-size 4096` 翻倍梯度更新）；<br>2. 外环新增指令能量平滑正则，修复自动加步学习率地板问题（下限 `4.5e-5`，自动加步刷新至 `9.0e-5`）；<br>3. 基地 DAgger 每轮步数从 `96` 扩至 `128` 步以覆盖完整 `2.56 s` 航程。 |
| `9cbe81e` | `outer_loop_env.py`, `train_rm2027_dual_specialist.py` | **彻底根治“96% 暴力老师学生抄不动”问题**：<br>1. 基地老师在看到绿灯前锁定横向 `ax = 0`（禁止盲飞期透视作弊，保留纵向抬升 `ay`）；<br>2. 外环平顺与能量正则定型为 `0.08 * d_ocmd² + 0.05 * ocmd²`，将指令幅值从暴力 `0.59` 压回平顺高容错弧线。 |
| `ad5968f` | `train_rm2027_dual_specialist.py` | 1. 全局评估升级为 **`1,000 场`**（消除 200 场抽样 `±2.8%` 方差导致误判 `best_outer_loop.pt` 和误停自动加步的 Bug）；<br>2. 新增 `--resume-student` **温和精磨模式**（`LR: 7e-5 → 2e-5`、`std: 0.075` 限幅 `[0.04, 0.12]`、`ent_coef: 0.0002`、缩短 Critic 预热至 `10` 轮），避免高命中模型续训震荡掉分。 |

---

## 二、小脑模型（Stage 1 内环）版本管理

历史失败版本（③ 号强下压、旧版不对称 ④ 号、早期草稿）已清理，目前 `runs/rl_models/inner_overload_*` 仅保留 **3 个有效参考版本**（均共用相同 90 维输入 → `128×128` MLP → 4 舵输出与 `CMD 0x05` 协议，无需改串口协议）：

| 编号 | 目录名 | 满舵左右 (`±4.8`) | 中档对称 (`±3.0`) | 转向滚转 | 纯下压 / 上拉 | 平飞误差 | 定位 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **① 号（原版）** | `inner_overload_flow_v2_20261220_1524` | `+2.65 / -2.69` | `2.9%` | `19.9°/s` | `-2.30 / +2.57` | `0.87` | 经典稳定基准（曾部署 STM32） |
| **② 号（2D斜向）** | `inner_overload_agile_2d_20261227` | `+2.59 / -2.77` | `6.8%` | `21.0°/s` | `-2.05 / +2.64` | `0.93` | 高横向爆发对照 |
| **④ 号（最新 `v4-Max`，推荐主线）** | `inner_overload_v4_balanced8dir_20261228` | **`+2.51 / -2.50` (`0.4%`)** | **`2.2%`** | **`16.5°/s`** | **`-2.17 / +2.67`** | **`0.88`** | **左右最对称、滚转最稳、8 方向均衡主线版本** |

> **小脑训练包络说明**：`v4-Max` 在 `9.5 ~ 19.5 m/s` 全空速（前哨低速段占 `40%`，基地中高速段占 `60%`）、1–2 级风、全天候温湿度气压、舵机/串口延迟和 IMU 噪声下训练，不依赖距离和视觉，一套小脑通用前哨与基地。

---

## 三、最新 1,000 场满随机化真实验收成绩单

所有成绩均在**完全相同的 1,000 场满随机化环境**下测得（`1–2 级风` + `1.2 m 散布` + `±0.5° 相机安装偏角` + `实机延迟`）：

| 目标 & 版本 | 配套小脑 | 1,000场顶板 `Plate` | 建筑命中 `Bldg` | 坠地 `Ground` | 中位误差 `CEP` | 权重路径（`runs/rl_models/...`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **基地（加训前存档）** | ④ 号 `v4-Max` | `79.20%` | `99.30%` | `0.70%` | `7.29 cm` | `archive_v4max_pre_finetune_20261230/base_79p5/best_outer_loop.pt` |
| **基地（温和精磨最新，当前最优 ④ 号）** | ④ 号 `v4-Max` | **`82.60%`** (`+3.40%`) | **`99.50%`** | **`0.50%`** | **`6.56 cm`** | `rm2027_specialist_base_20261230_051025/latest_outer_loop.pt` |
| *基地（① 号老冠军参考）* | *① 号原版* | *`88.40%`* | *`99.50%`* | *`0.50%`* | *`6.17 cm`* | *`rm2027_specialist_base_20261227_110340/best_outer_loop.pt`* |
| **前哨（加训前存档）** | ④ 号 `v4-Max` | `82.10%` | `94.80%` | `5.20%` | `7.42 cm` | `archive_v4max_pre_finetune_20261230/outpost_82p1/best_outer_loop.pt` |
| **前哨（温和精磨最新，当前最优 ④ 号）** | ④ 号 `v4-Max` | **`84.30%`** (`+2.20%`) | **`95.30%`** | **`4.70%`** | **`7.33 cm`** | `rm2027_specialist_outpost_20261230_035917/best_outer_loop.pt` |

> **配套教师模型（上帝视角上限）**：
> * `v4-Max` 前哨教师：`rm2027_teacher_outpost_20261229_023629/best_teacher_loop.pt`（**`96.5%`**，`CEP 3.85 cm`）
> * `v4-Max` 基地平顺无作弊教师：`rm2027_teacher_base_20261229_175401/best_teacher_loop.pt`（**`95.5%`**，`CEP 4.31 cm`）

---

## 四、交接操作命令手册

### 1. 接力精磨基地（从 `82.60%` 冲 `90%+`，已启用 1,000 场评估）
在 WSL Ubuntu 中执行：
```bash
cd /mnt/e/study/rl_LicheeRV_nano
/home/admin123/.venvs/rl-warp-learning/bin/python -u train_rm2027_dual_specialist.py \
  --targets base \
  --inner-ckpt runs/rl_models/inner_overload_v4_balanced8dir_20261228/best_inner_loop.pt \
  --base-teacher-ckpt runs/rl_models/rm2027_teacher_base_20261229_175401/best_teacher_loop.pt \
  --resume-student runs/rl_models/rm2027_specialist_base_20261230_051025/latest_outer_loop.pt \
  --bc-anneal-frac 0.0 \
  --n-envs 8192 \
  --ppo-steps 300000000 \
  --patience-evals 10 \
  2>&1 | tee runs/rl_models/local_base_v4max_polish_r2.log
```

### 2. PowerShell 实时查看训练进度
```powershell
# 实时滚动日志（Ctrl+C 退出不影响训练）
Get-Content E:\study\rl_LicheeRV_nano\runs\rl_models\local_base_v4max_polish_r2.log -Wait -Tail 15

# 只看关键成绩行
Select-String E:\study\rl_LicheeRV_nano\runs\rl_models\local_base_v4max_polish_r2.log -Pattern "BASELINE|PPO-|auto-extending|Plateau|FINAL" | Select-Object -Last 25
```

### 3. 导出实机部署 `.rlp` 模型（LicheeRV Nano / STM32）
**注意**：目前 `rl_vision/models/rm2027_outpost.rlp` 仍为旧导出，正式上板前请务必用最新权重重新导出：
```bash
# 导出最新基地大脑 + v4-Max 小脑
/home/admin123/.venvs/rl-warp-learning/bin/python rl_vision/tools/export_rl_policy.py \
  --outer runs/rl_models/rm2027_specialist_base_20261230_051025/latest_outer_loop.pt \
  --out rl_vision/models/rm2027_base.rlp

# 导出最新前哨大脑 + v4-Max 小脑
/home/admin123/.venvs/rl-warp-learning/bin/python rl_vision/tools/export_rl_policy.py \
  --outer runs/rl_models/rm2027_specialist_outpost_20261230_035917/best_outer_loop.pt \
  --out rl_vision/models/rm2027_outpost.rlp
```

---

## 五、关键避坑指南（交接必看）

1. **禁止热插拔不同版本小脑**：外环大脑与训练时绑定的内环小脑深度耦合，直接替换小脑会导致命中率骤降至 `0~2%`；更换小脑必须重新走 `Teacher → DAgger → PPO`。
2. **续训必须显式加 `--bc-anneal-frac 0.0`**：否则新脚本会从 `step=0` 重新套回前 30% 的老师 BC 约束，把学生已悟出的纯视觉策略拉回透视平均解。
3. **不要放开尾翼限幅到 `90°`**：尾翼失速角 `15°`，升力峰值在 `15°~45°`，超过 `45°` 升力反而跌向 `0`、只剩急刹车阻力（低速失速风险大），保持 `angle_limit_deg = 60.0°`。
4. **Windows 长时挂机防休眠**：在 WSL 训练前建议确认 `powercfg /change standby-timeout-ac 0`，并保持训练进程位于持续活跃的终端或任务上下文中，防止 Windows 自动休眠回收 WSL2。
