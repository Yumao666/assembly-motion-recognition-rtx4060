# AGENTS.md

## 项目目标

本仓库实现固定装配工位下的人体装配动作识别。第一版范围固定为：单人、固定工位、单路 RGB、任一时刻一个主动作。多视角同步、RGB-D、多人跟踪和目标检测仅保留扩展接口，不得在没有实现和验证时宣称已支持。

开启新对话后，先阅读本文件和 `README.md`，再检查 `git status -sb`、当前配置与测试状态。不得修改作为需求依据的原 Word/PPT 文件。所有代码和通用文档改动必须创建本地Git提交；不得只把最终实现留在临时补丁或Codex工作树中。

## 当前技术路线

- 主任务：对 2 秒视频窗口进行六分类，连续推理时另设低置信度状态 `unknown`。
- 版本3六类标签：`background`、`pick_part`、`align_and_join_part`、`route_flexible_part`、`place_part`、`confirm_ready`。
- 标签 ID、中文名、动作边界和混淆负例以 `configs/labels.yaml` 为唯一事实源。
- 默认模型：TorchVision `mvit_v2_s`，16帧、224×224、Kinetics预训练、RTX 4060 AMP；正式固定工位使用`formal_mvit_v2_s_workzone.yaml`生成的本地校准配置。
- 轻量模型：TorchVision `mc3_18`，16帧、112×112，可导出ONNX；数据与时序调试优先使用`formal_mc3_18_workzone.yaml`生成的本地校准配置。
- 姿态基线：`pose_tcn`，MediaPipe 身体与双手序列，仅用于 CPU/消融，不作为精细动作主模型。
- 研究模型：官方 OpenGVLab `videomaev2_small`，需要本地上游源码与显式检查点；不得默认随机初始化或假定精度最高。
- RGB 和由 RGB 提取的姿态只能称“双流”；接入真实深度或独立传感器后才能称多模态。

## 目录与关键入口

- `src/assembly_motion/cli.py`：统一命令行入口。
- `src/assembly_motion/data/`：采集、探测、校验、采样、转码、片段索引、姿态缓存。
- `src/assembly_motion/models/`：模型注册表与模型实现。
- `src/assembly_motion/training.py`：冻结主干、AMP、梯度累积、早停、断点与验证集校准。
- `src/assembly_motion/evaluation.py`：分类评估和连续时间轴评估。
- `src/assembly_motion/inference/`：离线视频、实时三线程推理、EMA 与时序状态机。
- `src/assembly_motion/fusion.py`：仅允许温度校准后、验证集搜索权重的晚期融合。
- `configs/`：基础、三档 RGB/姿态/VideoMAE V2 和合成烟雾配置。
- `scripts/setup_windows.ps1`：Windows 环境安装。
- `scripts/probe_cameras.py`：摄像头基础能力探测。
- `scripts/make_synthetic_dataset.py`：无真人信息的工程烟雾数据。
- `tests/`：单元与端到端集成测试。

## 环境基线

- Windows 10/11，Python 3.11。
- PyTorch 2.11、TorchVision 0.26、TorchCodec 0.11、CUDA 12.8、FFmpeg 7.1.1 Shared。
- 推荐硬件：RTX 4060 Laptop 8 GB。
- 项目虚拟环境默认位于 `.venv`，不要把虚拟环境提交到 Git。
- 评估、推理和导出从项目检查点加载时不得再次下载 Kinetics 权重；只有新训练且 `model.pretrained=true` 时加载预训练权重。

## 常用命令

```powershell
.\.venv\Scripts\Activate.ps1
assembly-motion --help

assembly-motion annotate --config configs\station_mvit.local.yaml --video VIDEO.mp4 --video-id VIDEO_ID
assembly-motion web
assembly-motion calibrate-workzone --config configs\formal_mvit_v2_s_workzone.yaml --video VIDEO.mp4 --time 12.5 --output configs\station_mvit.local.yaml

assembly-motion validate-data --config configs\station_mvit.local.yaml --verify-hashes
assembly-motion preprocess --config configs\station_mvit.local.yaml
assembly-motion train --config configs\station_mvit.local.yaml --run-name baseline_v1
assembly-motion evaluate --config configs\station_mvit.local.yaml --checkpoint runs\formal_mvit\baseline_v1\best.pt --split test
assembly-motion infer-video --config configs\station_mvit.local.yaml --checkpoint runs\formal_mvit\baseline_v1\best.pt --input VIDEO.mp4 --output runs\inference
assembly-motion infer-camera --config configs\station_mvit.local.yaml --checkpoint runs\formal_mvit\baseline_v1\best.pt --camera 0
assembly-motion robot-sim --events runs\inference\VIDEO_events.jsonl --workflow configs\hrc_workflow.yaml
assembly-motion hrc-coordinator --actions runs\inference\VIDEO_events.jsonl --robot-status runs\robot_status.jsonl --workflow configs\hrc_workflow.yaml --output runs\hrc_output.jsonl --state runs\hrc_state.json
assembly-motion benchmark --config configs\station_mvit.local.yaml --set model.pretrained=false --set train.batch_size=1
assembly-motion package-weights --checkpoint runs\formal_mvit\baseline_v1\best.pt --metrics runs\formal_mvit\baseline_v1\test\test_metrics.json --version v1.0.0 --output dist_weights\baseline_v1
```

`station_mvit.local.yaml`必须先由`calibrate-workzone`基于正式MViT配置生成。MC3使用单独继承正式MC3配置、但具有相同ROI的`station_mc3.local.yaml`。仓库工作区配置中的ROI只是示例值，不得直接当作正式校准结果。

验证修改：

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -q -m integration
```

合成端到端流程：

```powershell
.\.venv\Scripts\python.exe scripts\make_synthetic_dataset.py
assembly-motion validate-data --config configs\synthetic_smoke.yaml
assembly-motion preprocess --config configs\synthetic_smoke.yaml --no-transcode
.\.venv\Scripts\python.exe -m pytest -q -m integration
```

## 数据与实验约束

- `data/raw/` 原始视频只读，任何预处理都写入 `data/processed/`。
- 人工标注优先使用 `assembly-motion annotate` 可视化工具；`segments.csv` 仍是训练接口。只标有意义动作，未标注间隙由预处理自动抽取背景；本项目不进行框标注，也不新建`boxes.csv`。
- 工位ROI是每个固定相机的一次输入校准，使用`input.crop_mode/workzone_roi`并在训练、评估和推理中保持一致；它不是动作框。
- 不在文件名、CSV 或日志中保存姓名、学号、电话等身份信息；使用 `S001` 形式的匿名主体 ID。
- `splits.csv` 必须按 `subject_id` 隔离，同一主体的全部会话、视角和片段只能属于同一 split。
- 不得将真实视频、身份映射、模型权重、虚拟环境或 `runs/` 提交到 Git。
- 原始和派生视频统一1080p恒定30fps；训练片段与推理使用统一2秒窗口。MC3/MViT默认16帧，VideoMAE V2可用32帧；离线/实时更新步长默认0.5秒。
- 自动背景窗口必须完全位于无动作区，并距动作边界至少0.25秒；每个split的背景数默认不超过非背景类别样本数中位数。
- 正式配置的背景比例为2.0，底层函数为兼容旧调用仍默认1.0；`clips.csv`只含选中样本，全部候选必须写入`background_candidates.csv`并先按视频、再按空隙轮询。
- 自动/显式背景行已经是完整安全窗口，不得再施加速度变化或时间中心扰动，以免越过保护区混入动作帧。
- 水平翻转默认关闭，避免改变左右手、工具区和工位方向语义。
- MediaPipe 只对前后有可靠点的 1–3 帧短缺口插值，并保留 `observed` 掩码；长缺口不得补造。
- `unknown` 是推理拒识状态，不能与训练类别 `background` 合并。
- 旧九类及版本2六类标注和检查点与版本3六类协议不兼容，不得自动映射或继续推理。
- 不得在测试集调温度、阈值、EMA、最短片段、融合权重或模型超参数。
- 真实数据缺失时只能报告工程烟雾测试，不得把合成数据准确率当成真实动作识别精度。

## 训练和指标约束

- 默认预训练RGB模型：前 5 轮冻结主干，之后全量微调；AdamW；主干 LR `1e-4`、分类头 LR `1e-3`、权重衰减 `0.05`；5 轮 warmup、余弦退火、50 轮、标签平滑 `0.1`、10 轮早停。随机初始化的`pose_tcn`不得冻结主干。
- RTX 4060 默认 MViT：AMP、batch 2、梯度累积 4。显存不足时明确降低 batch 并相应增加累积，不得静默降低帧数或分辨率。
- 核心指标：主体隔离测试集 Macro-F1；同时保留逐类 Precision/Recall/F1、Balanced Accuracy 和混淆矩阵。
- 连续视频指标：帧级 Macro-F1、片段 F1@IoU=0.5、边界 MAE 和推理延迟。
- RGB/姿态融合前分别温度校准，并只在验证集搜索融合权重；验证集没有证明互补时保持单 RGB 模型。

## 实时与离线推理约束

- 离线和实时共用 EMA、校准阈值、最短片段和短间隔合并规则。
- 推理结果同时包含立即更新的`candidate`和防抖后的`stable`；低置信candidate必须是`unknown`，机器人只能消费stable完成事件。
- 验证集每类不足20条时跳过温度拟合并保存`temperature=1.0`；无OOD验证样本时不得声称unknown阈值已校准。
- 实时入口必须保持采集、推理、显示三个执行单元以及容量受限的“只保留最新窗口”队列；不得改成无界队列。
- 推理落后时丢弃旧任务，不能让摄像头显示持续积累延迟。
- 输出至少包括标注视频、片段 CSV 和时间轴 JSON；改变格式时同步更新 README 和集成测试。
- 离线推理还必须输出动作完成事件JSONL；`background/unknown`不产生事件。机器人模拟器只生成`simulated`任务请求，不得连接或驱动真实机器人。
- `hrc-coordinator`必须等待`robot_task_completed/failed`确认并按event_id去重；正式门槛达标前`robot_requests_enabled`保持false，`robot-sim`可在进程内临时启用。
- Windows UVC入口统一使用`data.camera_device.open_camera`，后端和FOURCC回退不得在collect/workzone/infer中各复制一套。
- 公开权重使用Safetensors模型包、配置、标签、模型卡和SHA256；不得直接上传含优化器和本地路径的训练检查点。
- 网页摄像头入口仍是实验性窗口预览，不是当前实时验收主链路；在完整复用公共状态机、事件协议和有界队列前，不得用于机器人联调结论。
- 网页MC3/MViT入口是全画面快速基线；网页未提供ROI校准或导入前，正式固定工位ROI训练必须使用命令行本地配置。每个网页项目的`background_candidates.csv`必须与其`clips.csv`一起保存在项目专属目录，禁止回落到全局`data/processed/`。

## 修改规则

- 开始修改前运行 `git status -sb`，保留用户已有修改，不覆盖无关文件。
- 优先复用模型注册表、统一配置和公共后处理，不为单个入口复制一套预处理逻辑。
- 增加标签或改变动作边界属于数据协议变更，必须提升`labels.yaml`版本并同步更新README、示例与测试，说明旧检查点不兼容。
- 新增模型必须在注册表中声明输入模态、帧数、尺寸和分类头参数组，并补模型输出维度测试。
- 新增依赖时更新 `pyproject.toml` 和 Windows 安装说明；研究依赖应保持可选。
- 修改完成后至少运行 Ruff 和相关 pytest；数据、训练或推理主链路变更时必须运行集成测试。
- 修改CLI参数或调度时必须增加调用`assembly_motion.cli.main()`的契约测试；只直接调用底层Python函数的集成测试不能代替真实命令入口测试。
- 通用测试规则必须同步更新`README.md`和本文件并提交。`TEST_STEPS.local.md`包含本机路径和试拍信息，按设计被Git忽略；修改本地步骤时，必须把可复用的规则同步到README/AGENTS后提交，禁止用`git add -f`提交该本地文件。
- 提交前显式检查暂存范围，排除`data/`真实内容、`runs/`、权重、`.venv`、设备信息和临时补丁。不得使用`git add -A`、`git add .`或`git add --all`。
- 不提交真实数据、下载的预训练权重、上游 VideoMAE V2 仓库、测试运行产物或设备身份信息。

## 最新测试与验收顺序

1. 环境检查：Python 3.11、FFmpeg 7.1.1、PyTorch/CUDA、`assembly-motion --help`与当前发布版本；版本元数据落后时重新执行可编辑安装。
2. 工程烟雾：生成合成数据，执行`validate-data → preprocess`，再运行Ruff、完整pytest和integration标记测试。
3. 数据试跑：手机数据只验证采集、标注、背景索引、MC3训练、离线/模拟实时推理；不得报告正式精度。
4. 正式数据：12名主体固定8/2/2划分，先校准工位ROI，再校验与预处理；检查`background_candidates.csv`和`clips.csv`逐split/逐视频分布。
5. 模型顺序：先用MC3确定数据质量、背景比例和连续验证集时序参数，再训练MViT ROI；固定后使用3个随机种子，测试主体只评估一次。
6. 推理验收：离线结果必须包含annotated MP4、segments CSV、timeline JSON、events JSONL和windows CSV；核对candidate/stable、unknown、动作开始/完成延迟和每小时误触发。
7. HRC验收：先运行`robot-sim`；正式`hrc-coordinator`保持`robot_requests_enabled: false`，未达到门槛或没有独立安全控制器时不得连接真实机器人。
8. 发布验收：运行benchmark和`package-weights`，检查Safetensors往返、模型卡、配置、标签与SHA256，禁止发布`best.pt`中的优化器和本地路径。

## 当前已验证基线

- 本机：NVIDIA GeForce RTX 4060 Laptop GPU，约 8 GB。
- MViT V2 Small，16×224，AMP：batch 1 前向+反向峰值约 1399 MiB；batch 2 约 2539 MiB。
- batch 1 纯模型推理约 38.7 ms/窗口，约 25.8 窗口/秒；这些是当前机器上的随机输入性能基准，不是端到端摄像头延迟或真实精度。
- 代码静态检查和完整自动化测试在首次交付时均通过；新对话中应重新运行，不能假定仍然通过。

## Git 与发布

- 默认主分支为 `main`，提交信息简洁描述完整改动。
- 推送前检查 `git status -sb`、`git diff --cached` 和测试结果。
- GitHub 发布使用 `gh`，先确认 `gh auth status`。不得在脚本、日志或聊天中输出 token。
- 正式模型、真实数据和大体积视频使用独立受控存储或 Git LFS 方案；在决定 LFS 配额和隐私策略前不要直接上传 GitHub。
