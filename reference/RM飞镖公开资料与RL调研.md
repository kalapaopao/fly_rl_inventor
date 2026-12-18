# RoboMaster 飞镖公开资料与「强化学习」调研

> 检索日期：2026-12-01
> 目的：确认公开资料中是否有战队在飞镖系统上使用强化学习（RL），并汇总可比对的技术资料。
> 结论先行：**未找到任何公开证据表明有战队在飞镖上使用强化学习。** 详见第 1 节与第 5 节。

---

## 1. 结论

1. **RM 社区 17 篇飞镖相关技术开源（2021–2026，含南航、深大、西交、西工大、大连理工、北理工、华科、华南师大、西南大学）全文均未出现「强化学习」字样**（0 命中）。
2. **GitHub 上与飞镖相关的 23 个仓库中，没有一个包含 RL 依赖或 RL 训练代码**（无 gym / gymnasium / stable-baselines / PPO / SAC / torch 训练脚本）。
3. 飞镖主流技术栈是：**弹道解算/查表 + 视觉（含神经网络检测）+ 云台 PID 或 MPC + 有控镖舵面姿态 PID**。
4. 战队自己给出的选型理由（深圳大学 RobotPilots，2026 制导飞镖开源原文）：
   > “控制算法尽量简单易于调试，同时降低成本以便量产，才能在赛场上打出真正的扭转战局的作用。”
5. RL 在 RoboMaster 生态里的真实落点是**另一个赛道**：AI 挑战赛的决策/对抗、以及少数导航与离线决策研究（见第 4 节），均与飞镖无关。

---

## 2. RM 社区飞镖技术开源（按赛季）

| 赛季 | 战队 | 标题 | 方法要点 | 链接 |
|---|---|---|---|---|
| 2026 | 大连理工 凌Bug | 飞镖系统技术报告开源 | 有控镖多气动构型、**MPC 轨迹规划 + 串级 PID 姿态**、视觉识别与状态估计、发射架能量解算 | https://bbs.robomaster.com/article/1942996 |
| 2026 | 西安交大 笃行 | 飞镖系统技术报告 + 开源 | 皮筋动力；固定靶 + 随机固定靶（2 次 4 中 4） | https://bbs.robomaster.com/article/1942144 |
| 2026 | 北京理工 DreamChaser | 300FPS 识别帧率 **FPGA** 制导飞镖（1/5 硬件篇） | FPGA 视觉流水线 | https://bbs.robomaster.com/article/1438280 |
| 2026 | 深圳大学 RobotPilots | 制导飞镖开源（机械/PCB/OpenMV） | 明确强调机械与硬件一致性优先、算法从简 | https://bbs.robomaster.com/article/1938958 |
| 2026 | 西安交大 笃行 | 低成本无控镖电源板 | 无控弹道方案 | https://bbs.robomaster.com/article/1884485 |
| 2025 | 西北工业大学 WMJ | 飞镖技术报告开源 | **四舵面制导镖**，机械/硬件/软件算法全链路 | https://bbs.robomaster.com/article/809863 |
| 2025 | 南京航空航天大学 长空御风 | 有控制导飞镖机械结构开源 | 有控镖结构 | https://bbs.robomaster.com/article/1297577 |
| 2025 | 西安交大 笃行 | 飞镖系统开源 | 命中固定靶 13 发 + 随机固定靶 15 发 | https://bbs.robomaster.com/article/803714 |
| 2025 | 华南师范大学 PIONEER | 飞镖镖体飞控硬件 V2.0 | 镖载飞控硬件 | https://bbs.robomaster.com/article/714440 |
| 2025 | 华北科技学院 风暴 | 飞镖系统开源 | — | https://bbs.robomaster.com/article/716349 |
| 2024 | 深圳大学 RobotPilots | 飞镖镖架制导设计方案 | **神经网络识别靶上绿灯 + PID 使 YAW 跟随** | https://bbs.robomaster.com/article/54097 |
| 2024 | 深圳大学 RobotPilots | 飞镖机械结构与测试方法 | 机械/测试 | https://bbs.robomaster.com/article/54096 |
| 2024 | 南京航空航天大学 | 飞翼制导飞镖机械设计 | 飞翼构型 | https://bbs.robomaster.com/article/345287 |
| 2024 | 大连理工 凌Bug | 有控飞镖开源 | 有控镖 | https://bbs.robomaster.com/article/54237 |
| 2022 | 南京航空航天大学 | 年度技术突破奖·飞镖打靶分享 | 打靶方法 | https://bbs.robomaster.com/article/9248 |
| 2022 | 南京航空航天大学 长空御风 | 飞镖系统开源 | 早期系统方案 | https://bbs.robomaster.com/article/9124 |
| 2021 | 西南大学 | 飞镖机器人机械开源 | 机械 | https://bbs.robomaster.com/article/8376 |

补充（有命中但未逐一核对正文）：
- 山东理工大学 齐奇战队 RM2026 飞镖系统开源文档（PDF）：复活赛 26 发 22 中，命中率 84%，含区域赛/复活赛命中统计。
- 浙江大学 HelloWorld（制导飞镖设计思路）、西安交大 笃行（硬件与算法思路）——由大连理工 2026 报告致谢中提及，说明存在队际技术扩散。

---

## 3. GitHub / Gitee 飞镖仓库（23 个中具代表性的）

| 仓库 | 说明 | 是否含 RL |
|---|---|---|
| https://github.com/Ruakker/dart_vision_26 | 制导镖镖体视觉系统（C，Cortex-A） | 否 |
| https://github.com/WUST-RM/wust_dart_vision | 武科大崇实战队飞镖视觉（镖体端） | 否 |
| https://github.com/floatpigeon/rmcs_dart_guide | 联盟队飞镖发射架制导模块（C++/ROS） | 否 |
| https://github.com/VINCENT-WHO/GUIDED-DART | 制导镖（C++） | 否 |
| https://github.com/illini-robomaster/dart_2025_trajectory | 轨迹跟踪（Python） | 否 |
| https://github.com/RobertOlomon/GuidedDartSim | MATLAB 制导镖飞行仿真（含查表生成 generateLookupTable） | 否 |
| https://github.com/HURS0219/dart_final_work | 制导飞镖控制代码库（STM32） | 否 |
| https://github.com/CoffeeCat0667/Marshland_RM_Dart_2027 | 2027 飞镖镖架控制主程序 | 否 |
| https://github.com/J-R-Young/2025RobMaster-Flying-Dart-Embedded | 2025 飞镖嵌入式（STM32F427 + FreeRTOS + 视觉伺服） | 否 |
| https://github.com/li718peizhe/feibiao | 全量工程：STM32F407/LibXR 固件 + **MuJoCo 仿真模型** + 调试日志 | 否（MuJoCo 用于发射机构验证，非 RL 训练） |
| https://github.com/Elucidater01/2024_Dart_Algorithm | 深大 2024 飞镖算法（靶灯识别 + PID 跟随） | 否 |
| https://github.com/Specialized123/RoboMaster-GKD | 飞镖视觉（OpenMV 类） | 否 |
| https://github.com/iowqi/DartGuidance | 制导飞镖 | 否 |
| https://gitee.com/plincubus/guided-dart | GuidedDart：基于 K230 的微型制导镖 | 否 |
| https://gitee.com/three-three-seven-four/rm2025-boomerang | 华北科技 风暴 RM2025 飞镖系统 | 否 |

---

## 4. RL 在 RoboMaster 里的真实落点（均非飞镖）

| 项目/事件 | 内容 | 链接 |
|---|---|---|
| HKU-ICRA/Pulsar | RM AI 挑战赛自博弈对抗训练平台 | https://github.com/HKU-ICRA/Pulsar |
| acyclics/AI-Motion-Planning | AI 挑战赛运动规划 + 最优控制 + RL | https://github.com/acyclics/AI-Motion-Planning |
| Yazhou-Z/ICRA-simulator | AI 挑战赛 2D 仿真器，面向 RL 训练加速 | https://github.com/Yazhou-Z/ICRA-simulator |
| touchgallgnat343/RMUC-OfflineRL | 用官方赛事数据做离线 RL（IQL / BC / Decision Transformer）做对抗决策 | https://github.com/touchgallgnat343/RMUC-OfflineRL |
| 中科院自动化所「深度强化学习团队」 | 公开报道称包揽 RoboMaster 2020 人工智能挑战赛三项赛道冠军及最高学术激励奖（未取得原文稳定链接，仅见于搜索摘要） | — |

---

## 5. 为什么飞镖几乎不用 RL（工程侧解释）

1. **一发定胜负、样本极少**：飞镖单场发射次数个位数，试错成本极高；RL 的样本效率与赛场上“必须命中”的要求冲突。
2. **误差预算极紧**：飞镖要打的靶面小、飞行距离远，弹道/气动/发射一致性误差占主导；这些是标定与机械问题，不是策略问题。
3. **一致性优先于最优性**：深大 2026 开源明确指出“轻微镖体损坏就可能导致一致性崩溃”，因此优先机械/硬件鲁棒 + 算法从简。
4. **可调试性**：赛场 3 分钟准备 + 现场排障，黑箱策略难以定位失败原因；PID/MPC 有明确物理意义与可观测量。
5. **算力与实时性**：镖载/架载控制器为 MCU（STM32F4）或轻量 SoC，推理与训练都不在链路上。

## 6. 如果要在飞镖上做 RL，值得考虑/不建议的切入点

不建议：
- 用 RL 替代固定靶的弹道解算与云台 PID（已有方案成熟，收益低、风险高）。

相对有价值：
- **随机移动靶的拦截**：目标运动预测 + 发射时机决策（时序决策问题）。
- **有控镖末端修正**：舵面控制律在气动不确定/风扰下的鲁棒性（可用 RL 训练残差策略，仿真中预训练 → 实车微调）。
- **发射参数自适应**：气压/皮筋批次差异下的能量-角度映射自校准（可用学习做回归/贝叶斯标定，严格说不是 RL）。
- **仿真域随机化**：MuJoCo 域随机化 + sim2real，是让任何学习方法可用的前提。

## 7. 检索方法与局限

- 渠道：DuckDuckGo HTML、360 搜索、GitHub REST API（仓库检索 + 文件树）、RM 社区文章正文抓取、arXiv API、Semantic Scholar/Crossref（限流未成功）。
- 抽样：RM 社区 17 篇飞镖文章全文关键词扫描；GitHub 23 个飞镖仓库；9 个代表性仓库文件树逐一检查 RL 依赖。
- 局限：
  - 只覆盖**公开**资料；战队内部实现不可见，不能断言“绝对没人用”。
  - 部分开源正文以图片/网盘 PDF 呈现，纯文本扫描可能漏检。
  - RM 社区文章正文由前端数据返回，抓取时以 SSR + 内嵌 JSON 为准，未登录态可能缺评论/附件正文。
  - 「强化学习」检索为精确中文串匹配，未覆盖“RL”“深度强化学习”等变体在图片中的出现。
