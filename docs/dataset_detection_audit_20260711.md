# D:\Projects\datasets 检测任务适配审计

审计日期：2026-07-11

本报告为只读盘点，没有移动、重命名或删除源数据。判断标准包括：图像可读性、检测框格式、图像与标签配对、类别定义、训练/验证划分、人工复核程度及类别规模。

## 总结

| 数据集 | 图像数 | 标注情况 | 推荐任务 | 可用等级 |
|---|---:|---|---|---|
| `project-20` | 630 | 630 个 YOLO 标签，999 框 | 手机使用状态检测 | A：可直接建基线 |
| `project-4` | 469 | 469 个 YOLO 标签，590 框 | 攀爬/跌倒/睡岗行为检测 | B：清洗后训练 |
| `water leakage.v4i.yolo26` | 3,691 | 全量 YOLO，6,656 框 | 地面积水/漏水区域检测 | A：可直接训练 |
| `leak_packages/newLeak/.../YOLODataset` | 149 | 全量 YOLO，139 框 | 机房漏水区域检测 | B：适合域适配 |
| `leak_packages/newLeak/train+tune` | 826 | YOLO + LabelMe，727 框 | 机房漏水区域检测 | B：合并清洗后训练 |
| `leak_packages/PJ_Baseline_03` | 3,554 | 多份重复标签目录，正框稀疏 | 漏水检测/困难负样本 | C：需去重重构 |
| `leak_packages/PJ_TEST_E2E_20260317` | 2,548 | 正框少，大量空标签 | 漏水 E2E 测试/负样本 | C：更适合测试集 |
| `smart_eye_sh16_20260604` | 3,227 | CSV 中 4,297 个模型预测框，仅 208 条已复核 | 多任务伪标签池/主动学习 | C：不可直接当真值 |
| `smart_eye_sh16_20260605` | 3,782 | CSV 中 4,940 个模型预测框，0 条已复核 | 多任务伪标签池/主动学习 | C：不可直接当真值 |
| `人体算法实验数据_frames` | 1,321 | 按任务目录分类，无检测框 | 行为分类；检测任务待标注 | D：不能直接训练检测器 |

## 各数据集建议

### project-20

- 类别：`NotUsePhone`、`UsePhone`。
- 图像 630，YOLO 标签 630，图像标签配对率 100%。
- 框数：NotUsePhone 673，UsePhone 326；坐标抽检无越界。
- 尺寸以 1920×1080 为主，少量 1280×720。
- 适合任务：人员使用手机/未使用手机的目标检测，亦可作为人员 ROI 上的状态分类数据。
- 注意：类别比例约 2.1:1；部署时应明确框标的是“人及其手机状态”，而不是小尺寸手机本体。

### project-4

- 类别：`climb`、`fall`、`other`、`sleep`。
- 图像/标签均为 469，590 个框，8 个空标签文件。
- 框分布：climb 4、fall 133、other 331、sleep 122。
- 适合任务：跌倒检测、睡岗检测；可尝试多类行为检测。
- 不建议直接训练四分类生产模型：climb 只有 4 框，严重不足；`other` 的框语义需确认。
- 建议：将 climb 补到至少数百实例；确认 other 是背景人员框还是其他行为；按原始视频分组切分，避免相邻帧泄漏。

### water leakage.v4i.yolo26

- 单类：`Standing Water`。
- train 2,103、valid 1,244、test 344，共 3,691 张；6,656 个框。
- 11 个空标签，所有图像均有对应标签文件，框坐标无越界。
- 多数图像为 640×640，已适配 YOLO。
- 适合任务：地面积水、水迹区域、明显漏水区域检测。
- 当前是最成熟的漏水训练集，可作为通用预训练/基线集。
- 风险：验证集占比较大；训练目录包含 1,958 个 JSON，需检查是否为增强或重复来源。正式评估应按视频/场景而非随机帧切分。

### leak_packages/newLeak

- `images/YOLODataset`：149 张、149 标签、139 框、11 个空标签，类别 Leak。
- `train`：125 张、114 个正框、11 个空标签。
- `tune`：701 张、613 个正框、123 个空标签。
- YOLO 坐标没有发现越界；同时保留 LabelMe JSON。
- 适合任务：真实机房场景漏水检测、对公共 Standing Water 模型做域适配。
- 建议把 train/tune 与 YOLODataset 做来源去重后统一为一个版本；按摄像头和视频来源切分，避免连续帧同时进入训练和验证。

### leak_packages/PJ_Baseline_03

- 3,554 张图；存在 `labels` 和 `labels_noClean` 两套标签目录。
- 扫描到 6,835 个 YOLO 标签文件，但仅 1,344 个正框，5,718 个空标签；标签文件数大于图像数，说明存在多版本/重复标签。
- 适合任务：漏水检测的基线重建、困难负样本挖掘。
- 不适合直接指向根目录训练。必须先选定唯一标签版本、按 stem 去重、建立 manifest，并抽检 LabelMe JSON 中异常 label 字段。

### leak_packages/PJ_TEST_E2E_20260317

- 2,548 张图、2,779 个标签文件；2,514 个为空标签，仅 360 个正框。
- 正样本稀疏，更适合作为端到端回归集和误报评估集，而非主训练集。
- 建议锁定为测试集，不与训练数据混用；优先核验 360 个正框和空标签是否确实代表无漏水。

### smart_eye_sh16_20260604 / 20260605

- 图像分别为 3,227 和 3,782 张；CSV 的 `box_details` 含像素坐标预测框。
- 主要预测类别包括 falling、sleeping_on_duty、person、UsePhone/NotUsePhone、Fight/NotFight、touching/not_touching、climbing、Smoking/NotSmoking、PPE 和 water_leakage。
- 20260604 仅 208/3,227 条标记为已复核；20260605 为 0/3,782。
- 因此它们是模型预测结果，不应直接视为人工真值。
- 适合任务：主动学习候选池、困难样本挖掘、预标注后人工复核；复核完成后可拆成手机、跌倒、睡岗、打架、越界触摸、攀爬、吸烟、PPE、人员和漏水等独立检测集。
- 小样本目录（例如某些异常仅 1–9 张）只能用于案例库，不能单独训练。

### 人体算法实验数据_frames

- 共 1,321 张，目录包含睡岗、跌倒、翻越栏杆及 `similar_backup`。
- 没有检测框，当前更适合图像分类或作为待标注素材。
- 若用于检测：先标注人员/行为框；`similar_backup` 很可能含近重复图，不能随机拆到训练和验证两侧。

## 推荐的数据集版本规划

1. `phone_state_v1`：以 project-20 为主，任务为 `NotUsePhone/UsePhone` 两类检测。
2. `human_behavior_v1`：project-4 中 fall/sleep，暂时排除 climb 和语义未确认的 other。
3. `water_leak_public_v1`：water leakage.v4i.yolo26，作为通用漏水基线。
4. `water_leak_datacenter_v1`：清洗合并 newLeak train/tune/YOLODataset，作为机房域适配集。
5. `water_leak_e2e_holdout_v1`：PJ_TEST_E2E_20260317，锁定用于误报与端到端回归。
6. `sh16_active_pool_202606`：两天 smart_eye 数据，只作为待复核主动学习池。

## 上线前必须完成

- 所有视频帧数据按视频、摄像头、站点分组切分，禁止逐帧随机切分。
- 对重复图片及 `similar_backup` 做感知哈希去重。
- smart_eye 预测框必须经过人工复核或设置明确的伪标签置信度策略。
- 统一类别名称，例如 `fall`/`falling`、`sleep`/`sleeping_on_duty`、`Leak`/`water_leakage`/`Standing Water`。
- 为每个版本生成不可变 manifest、类别映射、来源、许可信息和训练/验证/holdout 划分。
- 抽检空标签：确认其代表真实负样本，而不是漏标。
