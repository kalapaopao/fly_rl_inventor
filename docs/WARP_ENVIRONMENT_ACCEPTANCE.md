> 最新面板/链路版本：请使用 [WARP_PANEL_ACCEPTANCE.md](WARP_PANEL_ACCEPTANCE.md) 和 bash start_acceptance.sh check 验收。下文为上一轮版本记录；当前相机帧率已支持20–100Hz，最新源码/实测以 runs/warp_panel_acceptance 为准。

> 更新：温湿度、摩擦、微扭转和链路/IMU已补齐，当前专项验收以 [WARP_PHYSICS_AUDIT.md](WARP_PHYSICS_AUDIT.md) 为准。旧版本CPU差异和Torch对比数值仅作历史参考，不作为当前精度保证。

# Warp 仿真环境验收（不训练）

本轮先修复环境，等待你验收，再由你决定是否训练。没有启动 PPO、续训或修改 checkpoint。

## 1. 一条命令复验
在 WSL 中执行（已有依赖，无需安装）：

```bash
cd /mnt/e/study/rl_LicheeRV_nano
PYTHONPATH=. ~/.venvs/licheerv-sim/bin/python -B runs/warp_physics_audit/run_audit.py
```

会短时占用 GPU，生成 `runs/warp_physics_audit/audit_summary.json`、`regression.json`、`stress.json` 和各项参数检查记录；不读取训练checkpoint、不更新策略。脚本开始写入 running，成功才写 passed，失败不会保留顶层passed状态。

验收条件：
- `status: passed`、`training_started: false`、6项Warp回归0 failures/0 errors，以及天气/IMU/尾板等全部专项脚本退出0；
- 不活跃world状态改变量为0；第1、7、20子步终止后状态、最近距离、时间保持，奖励按首次终止指标计算；
- 真实地面和顶板接触类别正确，终端快照与首次终止子步一致，自动重置时钟归零；
- 首接触优先级 target > base > ground，终止后的接触不计入旧episode；
- 本轮只验收Warp动力学；不执行旧Torch/CPU兼容性回归；
- `health_50.episodes: 50`、`max_overflow: 0`、`normalization_unchanged: true`；这50局用固定零动作，只是环境健康检查，不代表策略命中能力；
- `stress.B: 4096`、120控制步、结束4096局、`max_overflow_flag: 0`。压测使用随机动作、rail、满难度和原生刚体DR，并在积分helper每次调用后检查overflow/nefc。
- 比对JSON的source_sha256与当前代码版本；不要拿不同版本日志混为一次验收。

如只做较快的专项检查：加 `--quick` 跳过50局健康检查和B4096压力。完整验收仍需上面的命令。

## 2. 面板验收（不用点开始训练）
重启面板：

```bash
~/.venvs/licheerv-sim/bin/python -B rl_train_panel.py
```

选择 `MuJoCo Warp (GPU)`，默认4096并行、cuda；rail保持勾选。当前日常面板只暴露Warp选项，默认引擎为Warp；历史CPU/PyTorch代码不作为本次用户验收入口。新建/续训应走 `train_rl_gpu.py --backend warp`。
Warp的“评估”按钮现在走 `warp_evaluation.py`，使用固定归一化/确定性策略，在同一Warp简化碰撞、所选rail和难度下评估50局。没有checkpoint时无需点击评估，先运行环境验收脚本。
“3D观看/回放”现调用warp_simulation_viewer.py；只做Warp状态的运动学绘制，不调用CPU mj_step推进飞行。当前显示简化碰撞几何体，旧CAD/RGB和独立控制器界面尚未全部迁移。

## 3. 验收之后的评估入口
本轮没有执行策略训练或checkpoint策略评估。将来有需要可只读加载checkpoint：

```bash
PYTHONPATH=. ~/.venvs/licheerv-sim/bin/python -B warp_evaluation.py runs/rl_models/你的运行目录 --episodes 50 --curriculum 1 --output runs/你的新评估文件.json
```

默认best，没有best会回退latest；model与vecnorm成对加载。输出文件已存在则拒绝覆盖，不写checkpoint。`--no-rail`用于明确关闭rail的实验；默认开启。观察归一化与回报归一化统计都检查不被评估修改。
旧 `eval_rl.py` 只作为遗留代码保留，不作为当前验收或推荐入口。GPU训练器在Warp模式周期评估已路由到同Warp评估；历史CPU及不同Warp源码版本的最佳分数/curriculum窗口不与当前窗口混用。新增元数据字段是向后兼容的描述信息，旧checkpoint权重/归一化格式不变。

## 4. 指标和容差边界
保留旧字段 median_min_dist_m，但它是鼻尖到目标的 **三维最近接近距离中位数**，不是严格的落点CEP50。新评估另列终端水平误差中位数和命中率Wilson95%区间；未把未命中落地样本伪装成命中点CEP。Warp面板和主要日志改用Closest 3D名称，少量legacy字段/历史日志可能仍叫CEP。

此前修复了终止后状态/指标污染与同环境评估问题，未改变Capsule/Box简化体：历史完整CPU mesh对照中仍有4–5ms接触差及fallback/接触机制差异，不能以“全部0ms”验收随机工况。当前又修复了Warp在轨IMU漏算弹射加速度的问题，旧CPU/Torch的在轨IMU对照数值不再作为验收标准；当前标准是运动学比力及传感器量程验证，详见专项验收说明。不包含实机标定或sim-to-real保证。

## 5. 源文件与恢复
修改：gpu_dart_env.py、train_rl_gpu.py、rl_train_panel.py。
新增：warp_evaluation.py、tools/checks/warp_environment_acceptance.py、本说明。
原件、逐文件差异、SHA256、最终测试和恢复脚本位于 `runs/warp_env_acceptance/`。恢复脚本会先检查全部文件hash；若有后续修改则拒绝覆盖。新增文件恢复时移到任务目录下保存，不直接删除。正式训练仍等你验收后再启动；本轮没有后台训练任务。

## Warp单次预览入口

```bash
bash start_simulation.sh --lite-view --no-front-preview --seed 42
```

默认也是Warp，不提供CPU回退。SPACE发射/暂停，R同种子重置，N下一种子，1跟随/2全场/3基地视角。可用 --no-rail、--no-domain-randomization、--seconds、--speed、--no-aero；--no-aero只关闭自由飞行气动力，保留共享rail阻力模型。参数帮助：bash start_simulation.sh --help。

当前是同训练环境的简化几何诊断视图，不等于旧试飞应用所有功能都已移植。独立 guided/stabilize/sweep/servo-static 控制模式、原RGB相机采集及部分配置覆盖参数尚未支持，会报错退出而不是静默降级。气动由原CAD抽取的32面元参数独立计算，不由显示网格的面数决定。实际GLFW鼠标/键盘完整人工验收仍需用户进行。
