# 项目使用导航

## 常用入口（命令不变）

```bash
~/.venvs/licheerv-sim/bin/python -B initialization_editor.py
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer
```

- `simulation_randomization.json`：当前试飞统一随机化配置。
- `initialization_editor.py`：可视化编辑范围。
- `ship_launch_trial.py`：自由飞行试验与实时面板。
- `dart_base_scene.py`：静态场景预览。
- `turntable_env.py`：独立转台强化学习环境，尚非飞船训练环境。
- `docs/`：功能说明、验收与限制。
- `mod/`：原始机械模型和生成资产。
- `runs/`：历史实验、截图、日志与修改备份，不在本次整理中删除。
- `真实飞行数据/`：实机记录，保留原位置。
- `reference/`、`samples/`、`mind map/`：参考资料、样例、设计资料。
- `tools/checks/`：检查脚本。
- `tools/model/`：模型转换、网格处理与赋色工具。

## 检查工具新路径

从项目根目录执行，例如：

```bash
~/.venvs/licheerv-sim/bin/python -B tools/checks/randomization_check.py
~/.venvs/licheerv-sim/bin/python -B tools/checks/flight_environment_check.py
```

原文档中根目录下的同名检查脚本，现在在 `tools/checks/`；模型处理脚本现在在
`tools/model/`。这些辅助命令路径有所变化，主程序命令保持。
模型工具可能重建资产，不能把它们当成只读检查批量运行。

## 为什么还有一些根目录文件

运行模块依赖同目录配置、模型根路径及旧入口，暂留根目录以保持兼容。
本次只移动独立工具，不对核心架构做大范围迁移。没有删除旧记录来让目录显得整洁。

## 回退

本次 `runs/organization_*/manifest.json` 记录逐文件的新旧路径；同目录before/
保留移动前原文件。先确认没有后续修改，再按清单将before文件恢复到原路径，
停用tools中的对应副本；不必删除实验记录。不要覆盖其他后续改动。

## 本次验证

55 个 Python 文件语法解析及主入口导入通过；0.02 秒短时试飞完成；环境检查 7 项通过。
randomization_check.py 的 initial==old_initial 断言失败，整理前原脚本也复现相同失败；未在整理任务中修改其逻辑。
未重新进行 GUI 人工验收，也未运行会重建资产的模型处理工具。详细清单与结果见 runs/organization_20261206_180743/。

## 快速开始下一轮

试飞窗口按 N：保存当前一轮，切换到派生的新根种子，重建场景并自动发射；窗口可能短暂关闭再打开。按 R / Reset 仍是相同条件回到待发射，空格发射。N 保留命令行覆盖及配置；关闭的随机化、显式 --speed 和固定的子配置种子不会因 N 自动解除。每轮记录独立保存。
