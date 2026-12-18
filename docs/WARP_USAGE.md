# Warp 仿真与面板使用说明（WSL）

本项目日常入口不再弹出统一菜单。请在 WSL 中按需要单独启动一个窗口；不要同时打开多个预览或重复运行自动验收。

## 进入项目目录

```bash
cd /mnt/e/study/rl_LicheeRV_nano
```

## 单次仿真（Warp GPU）

```bash
bash start_simulation.sh --seed 42
```

这是单环境可视化预览，不是 PPO 训练。启动脚本调用 `warp_simulation_viewer.py --viewer`，不回退到 CPU MuJoCo 动力学。可视化默认使用完整 CAD 场景；`--seed 42` 固定随机种子以便复现。退出时关闭仿真窗口。

仅在检查简化碰撞代理时使用：

```bash
bash start_simulation.sh --collision-view --seed 42
```

该模式只改变碰撞诊断视图，不是原飞船外观，也不是气动面元视图；不要用它验收 CAD 外观。外观、固体碰撞代理和气动面元的区别见[场景说明](WARP_VISUAL_SCENE.md)及[面板验收说明](WARP_PANEL_ACCEPTANCE.md)。

## 三个独立窗口

每条命令单独运行，需要哪个开哪个；面板运行不会自动启动训练。

### ① 环境参数（初始化 / 天气 / DR 与传感器）

```bash
~/.venvs/licheerv-sim/bin/python -B initialization_editor.py
```

修改并保存的参数在重启 Warp 预览或训练后生效；运行中的训练不热更新。

### ② 通讯链路与四尾板监控

```bash
~/.venvs/licheerv-sim/bin/python -B link_monitor_panel.py
```

预览运行时，该面板可以连接当前 Warp B=1 预览会话，对受支持参数请求热改，并以预览状态回读为准。没有连接预览时，内置 UART 台架只是独立协议演练，不代表 Warp 飞船闭环或真实 STM32/UART 通讯。该面板热改不作用于训练中的环境。

### ③ RL 训练资源面板

```bash
~/.venvs/licheerv-sim/bin/python -B rl_train_panel.py
```

打开面板本身不会训练。检查断点、资源设置与引擎后，只有点击“开始 / 续训”才启动训练；“评估”是单独的评估动作。当前面板引擎实现应以代码中 `ENGINE_WARP` 和训练启动日志为准；若界面出现非 Warp 选项或日志显示 CPU 后端，应停止该次任务并检查配置，不要把它当作 Warp 训练。

## 参数化启动（兼容入口）

需要简写时，以下入口分别只打开对应窗口，不再启动菜单：

```bash
bash start_acceptance.sh sim --seed 42
bash start_acceptance.sh init
bash start_acceptance.sh link
bash start_acceptance.sh train-panel
bash start_acceptance.sh --help
```

也可以直接运行上面的独立命令。旧的统一 GUI 菜单已从 `start_acceptance.sh` 默认入口移除；自动验收命令 `bash start_acceptance.sh check` 会运行多项检查，可能显著占用 CPU、内存和 GPU，不是日常启动命令。

## 为什么 Warp 预览可能比原 CPU 窗口卡

- **GPU 物理不保证 GUI 更流畅。** Warp 加速的是物理批处理；单环境可视化还要同步状态并绘制窗口。Windows/WSL 的图形呈现、GPU/CPU 同步和驱动路径会影响交互帧率。
- **默认画的是完整 CAD。** 本项目记录的场景包含约 866 个网格资源、约 2,583,646 个三角形。`--lite-view`（如果使用）只减少部分远景对象，不等于低多边形飞船。完整 CAD 的加载、变换和绘制可能造成明显启动/交互开销；这是合理嫌疑，但不能仅凭截图断定它是唯一根因。
- **批量训练和单环境预览不是同一负载。** 大批量 Warp 更适合无窗口并行训练；单环境可视化主要是检查与演示，FPS不能代表训练吞吐。不要为了追求面板/窗口流畅就改变训练物理或切换成不一致的评估环境。
- **自动验收不是轻量启动。** 完整 CAD 比较和大批量压力项会临时占用大量资源。只在专门验收时运行，完成后等待相关进程退出。

一次现场资源检查（2026-12-16）时，WSL 空闲约 445 MiB 已用内存、GPU 4% 利用率/1418 MiB 显存占用；该读数只代表检查时刻，不是性能保证。此前的高内存峰值来自重型完整场景验收/预览链路，不能归因于“菜单窗口本身”。如果卡顿复现，先关闭不需要的预览/验收窗口，再在 WSL 执行：

```bash
ps -eo pid,ppid,rss,%cpu,etime,args --sort=-rss | head -15
free -h
nvidia-smi
```

不要直接 `wsl --shutdown`，它会关闭该 WSL 实例中的其他工作。先退出本项目窗口；若仍卡顿，记录上述进程、内存、GPU 利用率以及复现步骤，再决定是否对 CAD 显示做独立降载。当前没有在本次任务中启动仿真、训练或压力验收。

## 物理层边界

Warp 刚体/接触、碰撞代理、气动模型是不同层：碰撞代理决定固体接触；气动由气动面元模型读取状态产生力/矩，不是对 CAD 网格做 CFD。训练使用批量 Warp 后端，单次预览使用 Warp 后端，但批量训练和 B=1 GUI 预览在渲染、批次形状和负载上不同。模型是否足够代表真机仍需实机标定，本说明不作真实性或训练成功保证。
