# Warp 面板、配置、通讯链路验收

## 独立入口（WSL）
```bash
cd /mnt/e/study/rl_LicheeRV_nano
bash start_simulation.sh --seed 42
~/.venvs/licheerv-sim/bin/python -B initialization_editor.py
~/.venvs/licheerv-sim/bin/python -B link_monitor_panel.py
~/.venvs/licheerv-sim/bin/python -B rl_train_panel.py
```
统一 GUI 菜单已从日常入口撤下。请只启动需要的窗口；具体功能和卡顿排查见[Warp 使用说明](WARP_USAGE.md)。`start_acceptance.sh` 保留 `sim/init/link/train-panel` 简写，但无参数只显示帮助，不打开菜单。
仿真命令打开 Warp 单次预览，不自动训练。三个独立 Tk 面板分别为 `initialization_editor.py`、`link_monitor_panel.py`、`rl_train_panel.py`。初始化面板包含初始化、天气、DR/传感器参数组；未发现第四个独立调参 GUI。

**默认仿真窗口已恢复原CAD飞船、基地材质/绿灯、场地和发射轨**，不再把14个碰撞代理当默认外观。绘图读取同一Warp状态，未切回CPU动力学。详见[场景恢复说明](WARP_VISUAL_SCENE.md)；旧碰撞诊断外观只在显式--collision-view时使用。

也可分别打开：
```bash
bash start_simulation.sh --seed 42
~/.venvs/licheerv-sim/bin/python -B initialization_editor.py
~/.venvs/licheerv-sim/bin/python -B link_monitor_panel.py
~/.venvs/licheerv-sim/bin/python -B rl_train_panel.py
```

## 参数何时生效
- 初始化/天气/DR/传感器：校验并保存simulation_randomization.json，重启预览或训练。运行中的训练不热读配置。root seed在预览CLI未提供--seed时生效；--seed优先。
- 通讯面板：只对当前B=1 Warp预览会话热改，等待状态回读显示“热改已回读”，不是写出JSON即宣称成功。错误请求整体拒绝；过期/其他会话请求不生效。热改时清空旧时序队列，避免混合两种延迟；重置预览保留当前会话显式热改，关闭后不影响新会话。结束后状态锁存在首次终止时，按R重置后再热改；不要同时打开多个预览争用单一监控状态文件。
- 通讯“保存到统一配置”：保存全部13项；servo_link.randomization_enabled设为false，采用面板固定值。若要链路DR，在初始化面板重新开启并设置范围。保存前自动备份。相机帧率沿用camera_randomization.capture_fps；新增可选link_runtime保存视觉发送频率、视觉处理耗时、检测负载及PWM频率。旧JSON无需迁移，缺省读取兼容值。
- 三档只改资源/保存评估频率，不改物理、rail、DR、难度、奖励、学习率或用户总步数。切档需先暂停保存，再续训；不能热切已创建的并行环境。

## 通讯含义必须区分
**Warp预览/训练：**相同的张量统计等效时序链路：50Hz策略动作→指令延迟/抖动/丢包/损坏拒收→看门狗→可配置PWM锁存/限幅/限速/滞后→原生关节；200Hz IMU及传输延迟，解析视觉采集/处理/交付时钟。没有执行STM32固件，不产生真实UART二进制帧，也没有0x02字节回传。诊断计数来自实际环境队列和时钟，尾板实角读取Warp关节，不伪造MCU状态。

**内置UART台架：**使用现有UART v2编码/CRC解析、虚拟STM32控制器和舵机类，独立合成输入；不是Warp飞船闭环，也不是实板。面板保留这项功能用于协议故障演练，但明确显示与Warp模式不同。不能拿台架通过替代Warp通路验收。

## 三个资源档位
|档位|并行环境|PPO batch|CPU线程|nice|
|---|---:|---:|---:|---:|
|轻量后台|256|1024|2|10|
|日常均衡|1024|2048|4|5|
|全速挂机|4096|4096|4|0|

rollout仍为每环境16控制步，batch均整除rollout总样本。较小档位降低并行内存和每轮计算量，**不是GPU百分比/功耗硬限额**，nice仅影响CPU调度。三档实测环境吞吐/显存见runs/warp_panel_acceptance/resource_*.json，不是含PPO优化器的训练吞吐或峰值显存。4096上限不继承旧Torch16k/32k未经验证预设；不自动把全速档改成350M训练预算。

## 手动验收顺序（不要点开始训练）
1. 启动Warp单次仿真，再启动通讯面板；默认完整CAD总览，2近看飞船/发射轨、1总览、3/4机头相机、5基地。SPACE发射，R重置、N换种子。H辅助线、P实际参数、TAB原生侧栏；默认隐藏原生侧栏，鼠标可自由拖动/缩放。
2. 通讯面板确认“Warp张量等效链路”，不是内置演练；改变PWM100/400Hz、延迟、限速等，点击立即应用，等待“热改已回读”。观察PWM/接收计数和实际关节条形图。零动作开环时没有主动转向指令，不应凭“尾板没转”判为链路失效；自动专项以非零动作验证。
3. 初始化面板先只查看/校验，参数文件未保存不会生效。要试改请记住自动备份路径；固定值value与随机区间range取决于对应randomization_enabled开关。课程难度低于1会对扰动/延迟缩放，验收完整参数使用curriculum=1。
4. 训练面板逐个点三档，检查并行数/batch变化、引擎只有Warp、设备CUDA，rail设置和总步数不随档位悄悄变化。只验收，不点开始/续训。
5. 非默认RGB噪声、随机采集帧间隔、分段独立seed等未支持项在保存/初始化时明确拒绝。show_region控制初始化编辑器2D示意及3D的H区域辅助线，不是训练碰撞几何。

## 完整自动复验（不训练）
```bash
bash start_acceptance.sh check
```
会运行配置临时副本保存/重载、13项热更新回读、会话隔离、频率与延迟/看门狗、隐藏Tk窗口回调、三档真实Warp短时资源测试，以及Warp物理/终止/奖励/50局零动作健康/B4096压力回归。GUI测试不点击真正启动进程：Start回调仅截获并检查命令，不创建训练器。测试不改生产JSON或checkpoint。

结果以runs/warp_panel_acceptance/acceptance.json的当前source_sha256、status及每条命令exit_code为准。--skip-gui只用于无显示服务环境，不能据此宣称GUI通过。详细变更、失败记录和回退方法见同目录REPORT.md。真实手工窗口交互、实板通讯、实机标定及正式PPO效果不在自动测试保证范围内。
