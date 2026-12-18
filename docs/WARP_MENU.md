# 旧统一菜单与场景说明（菜单入口已退役）

统一 GUI 菜单已从日常入口撤下。请按需分别启动仿真或面板，命令见[Warp 使用说明](WARP_USAGE.md)。`start_acceptance.sh` 不带参数现在只打印帮助，不会启动此菜单。

菜单脚本 `warp_acceptance_panel.py` 仍留在项目中供源码审阅，但不再作为用户入口；本说明保留其场景/物理层边界记录。

单次Warp仿真通过以下命令启动：
```bash
cd /mnt/e/study/rl_LicheeRV_nano
bash start_simulation.sh --seed 42
```

`start_simulation.sh` 默认显示完整CAD场景；运行该窗口会产生显示与同步开销。训练面板不会由此命令启动。

## 仿真显示选择
- **完整CAD场景（默认）**：原飞船、基地及发射轨外观。
- **完整CAD轻量显示**：只去掉远处前哨装饰，保留原飞船/基地。
- **简化碰撞诊断**：显示Capsule/Box碰撞代理，**不是实际飞船完整几何，也不是气动面元图**。
三种显示使用同一Warp物理环境，不会附加--no-aero、--no-rail或关闭DR。默认固定seed42方便重复验收；取消固定时，使用统一配置种子规则。参数/通讯生效规则仍见WARP_PANEL_ACCEPTANCE.md。

碰撞诊断视图可显式使用：`bash start_simulation.sh --collision-view --seed 42`。这只影响显示模式，不改变气动面元来源。

## CAD、固体碰撞和空气动力不是一个几何模型
|层|使用的数据|用于什么|不代表什么|
|---|---|---|---|
|外观|原CAD三角网格/材质|画出原飞船和场景|不保证每个显示三角面参与碰撞或流体计算|
|固体碰撞|Warp的Capsule/Box代理|撞基地/地面、接触求解、终止分类|不是原飞船完整几何，不是受流面积|
|气动|由原CAD提取的32面元：机身8、固定翼12、活动尾板12|相对气流产生的力/力矩/尾板铰链力矩|不是空气粒子撞CAD网格的CFD，也不是实物风洞验证|

**额外边界：**当前_compute_aero_wrench还保留由质量/惯量导出的惯性等效盒阻力项，盒尺寸不是Warp碰撞代理的尺寸。它是另一层阻力近似，不能把现有气动描述成“完全逐三角面精确受流”。是否与32面元组合后准确代表实机，仍需独立标定；本轮不调整系数或删除该项。

代码来源链：dart_rl_env.build_fast_scene_bundle先对原场景调用flight_aerodynamics.configure；_extract_panel_strip_geometry读取原CAD视觉网格，缓存面元数据；之后才strip视觉并构建Warp碰撞模型。gpu_dart_env从缓存提取f_center / w_area / m_area等字段计算气动，不从碰撞Capsule/Box表面积计算32面元气动。

“分开”不表示运动永远互不影响：碰撞改变速度、姿态或尾板关节后，气动力会随这些真实状态变化；相同状态下换显示模式不会改气动数据。

## 实际验证（不训练）
```bash
PYTHONPATH=. ~/.venvs/licheerv-sim/bin/python -B tools/checks/warp_menu_check.py
```
菜单回调使用截获的Popen验证路由，不启动子训练器；错误种子、禁止直接训练器、退出码/日志、帮助说明均检查。另从原CAD重新提取气动数组，与实际Warp环境16个几何字段逐元素比对；固定状态/惯量/风/尾板角时，将GPU碰撞代理尺寸乘1.35，验证空气力/力矩/铰链力矩不变。扰动期间不步进，不把此测试误说成“碰撞不会影响气动”或“气动已实机验证”。

结果见runs/warp_menu/verification.json、aero_provenance.json及REPORT.md。没有启动RL训练，原气动、碰撞、物理源码及生产参数JSON未改。
