# 原场景显示恢复：完整CAD外观 + 同一Warp物理

先前把14个碰撞代理直接当默认场景，是错误交付。原始CAD资产没有删除；本轮恢复原飞船、基地彩色/徽标/绿灯、场地和0.5m发射轨显示。

## 原命令不变
关闭旧窗口，重新启动：
```bash
cd /mnt/e/study/rl_LicheeRV_nano
bash start_simulation.sh --seed 42
```
默认完整场景总览；2近看原飞船和发射轨、1总览、3机头相机、4旋转机头相机、5基地；SPACE发射/暂停、R同种子重置、N下一种子、H辅助线、P实际参数、TAB原生侧栏。侧栏默认隐藏；不再每帧重写鼠标的方位/缩放。

--lite-view只去掉远处前哨装饰，保留完整飞船和基地外观。--collision-view才是14代理体的专用诊断视图，不是默认场景。--no-front-preview保留兼容；旧独立RGB采集/识别窗口没有在本轮完整移植，3/4只是直接看渲染相机，不假装成为RL的RGB检测输入。

## 两层的职责
- **动力学与终止：**仍是原GpuDartVecEnv Warp GPU、相同14个简化碰撞体、rail、DR、32面元气动、传感器与奖励。没有修改gpu_dart_env.py或warp_collision_model.py，没有CPU time integration。
- **显示：**warp_visual_scene.py从原场景生成器读取完整CAD资产/材质/灯光，禁用渲染模型的接触；按关节/刚体名称映射Warp原始qpos及每world惯量字段，尾板独立跟随真实关节。滑轨/支架随当前随机发射状态重新定位，滑块随rail_s显示；不重新用CPU计算一条飞行轨迹。
- 渲染模型编译/运动学变换可在CPU上执行，光栅化由OpenGL完成；只调用运动学/相机/腱几何更新，不调用CPU mj_step或用mj_forward同步飞行。
- 显示完整CAD不代表训练接触突然变成完整三角网格。两种显示模式的Warp运动相同；碰撞简化近似及实机标定边界仍保留，不以精美画面证明真机真实性。

## 专项验证（不训练）
```bash
MUJOCO_GL=egl PYTHONPATH=. ~/.venvs/licheerv-sim/bin/python -B tools/checks/warp_visual_scene_check.py
```
在runs/warp_visual_restore输出visual_check.json以及场地、飞船/发射轨、基地、机头相机的实际渲染PNG。检查完整模型不是14几何体、原CAD与材质存在；相同seed/动作在完整显示和诊断显示下qpos一致；机身/四尾板姿态映射、相机安装、R/N重置、渲染不推进物理均有断言。运行时CPU动力学被显式禁用以防回退。

面板完整自动验收仍用bash start_acceptance.sh check，现已纳入此显示专项；之前16项报告属于旧显示版本，不能拿来证明原场景已恢复。当前专项记录及恢复方法见runs/warp_visual_restore/REPORT.md。没有启动训练；完整CAD的加载/绘图开销高于14代理诊断图，不保证任意窗口大小实时满帧。
