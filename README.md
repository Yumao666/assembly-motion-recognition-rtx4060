# 人体装配动作识别（Windows / RTX 4060）

这是一个面向固定装配工位的、可运行和可扩展的人体动作识别工程。第一版范围严格限定为：**单人、固定工位、单路 RGB、任一时刻只有一个主动作**。工程覆盖摄像头采集、数据校验、恒帧率预处理、可选姿态缓存、训练、主体隔离评估、完整视频识别、实时摄像头识别、RTX 4060 基准测试和轻量模型 ONNX 导出。

当前仓库不包含真实装配训练视频，因此不提供或虚构九类动作的识别精度。仓库提供不含真人信息的合成视频生成器和端到端烟雾测试；采集真实数据并训练后，才可形成正式精度报告。

## 1. 方案审阅结论

原初期检查表、申请书和答辩 PPT 中值得保留的设计包括：按人员隔离训练/验证/测试、多视角和干扰条件采集、RGB 与姿态对照、迁移学习、按计算平台配置模型，以及独立校准后再做决策级融合。

本工程对原方案作了以下修正：

- 不宣称“首个装配动作数据集”。已有公开的 [HA4M 数据集](https://pmc.ncbi.nlm.nih.gov/articles/PMC9718853/)包含 RGB、深度、点云和骨架数据。
- MediaPipe 单目姿态的 `z` 是相对几何量，不等于深度相机测得的真实三维坐标。严重遮挡时姿态也会失效。本工程只对 1–3 帧、前后均有可靠检测的短缺口插值，并保留 `observed` 掩码；长缺口不补造轨迹。
- YOLO 适合检测人员、手部、工具、零件或静态工序提示，不适合作为“拧紧、插接、对齐”等时序动作的主分类器，因此没有放入默认分类链路。
- SlowFast 可作为论文对照，但默认工程模型采用维护和部署更简单的 TorchVision 视频模型。
- `videomaev2_small` 是可选高精度研究路线，而非预设的“必然最高精度”。它必须在相同主体隔离验证集上胜过默认模型，才应被采用。官方项目与检查点见 [OpenGVLab/VideoMAEv2](https://github.com/OpenGVLab/VideoMAEv2)。
- RGB 和从 RGB 提取的姿态在本文称为“双流”，不称为真正多模态；只有接入 RGB-D、力/扭矩等独立传感器后才称多模态。

不会修改作为需求依据的原 Word/PPT 文件。仓库代码与 README 是独立交付物。

## 2. 系统架构

```text
USB/工业相机
     │
     ├── collect ──> data/raw（原始视频，只读）
     │                    │
     │                    ├── videos.csv
     │                    ├── segments.csv
     │                    └── splits.csv（按 subject_id 隔离）
     │
     └── validate-data -> preprocess -> clips.csv / 可选姿态缓存
                                      │
                 ┌────────────────────┴────────────────────┐
                 │                                         │
          train / evaluate                           infer-video
                 │                               标注 MP4 + CSV + JSON
                 ├── best.pt / last.pt
                 ├── config / labels / environment
                 ├── metrics / confusion matrix
                 └── calibration / TensorBoard

摄像头 -> 采集线程 -> 2 秒环形缓冲 -> 有界最新窗口队列 -> 推理线程 -> OpenCV 显示
```

主要代码位于 `src/assembly_motion/`：

- `data/`：采集、视频探测、数据校验、采样、恒帧率转码、片段索引、姿态缓存。
- `models/`：`pose_tcn`、`mc3_18`、`mvit_v2_s`、`videomaev2_small` 注册表。
- `training.py` / `evaluation.py`：可恢复训练、校准和主体隔离评估。
- `inference/`：离线与实时共用预测器、EMA 平滑、拒识和片段合并。
- `benchmark.py` / `export.py`：硬件实测与 ONNX 导出。

## 3. Windows 安装

### 3.1 基线环境

- Windows 10/11 64 位。
- Python 3.11 64 位。
- NVIDIA 驱动支持 CUDA 12.8。
- PyTorch 2.11、TorchVision 0.26、TorchCodec 0.11、FFmpeg 7。
- 推荐 RTX 4060 Laptop GPU 8 GB；CPU 也可运行姿态和轻量模型，但速度较低。

TorchCodec 必须与 PyTorch 版本匹配；旧 TorchVision 视频解码接口处于移除流程，因此本工程优先使用 [TorchCodec](https://github.com/meta-pytorch/torchcodec)，不可用时才回退 OpenCV 解码。

### 3.2 自动安装

在项目根目录打开 PowerShell：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1 -InstallFFmpeg
.\.venv\Scripts\Activate.ps1
assembly-motion --help
```

只检查 Python、虚拟环境、FFmpeg 和 winget，不安装或升级任何内容：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1 -CheckOnly
```

安装脚本刻意只使用 ASCII 文本，以兼容会把无 BOM UTF-8 脚本按系统 ANSI 编码读取的 Windows PowerShell 5.1。

需要姿态基线时：

```powershell
.\scripts\setup_windows.ps1 -WithPose
```

需要 VideoMAE V2 时再安装研究依赖：

```powershell
.\scripts\setup_windows.ps1 -WithVideoMAEV2
```

安装脚本将 PyTorch/TorchVision 从官方 CUDA 12.8 wheel 源安装，其他项目依赖以 editable 模式安装。FFmpeg 安装后若当前终端仍无法识别，关闭并重开 PowerShell。

确认 GPU：

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
ffmpeg -version
ffprobe -version
```

## 4. 摄像头选型与工位布置

### 4.1 设备选择

| 阶段 | 推荐设备 | 用途与限制 |
|---|---|---|
| 流程试采 | 支持 1080p60 的 [Logitech Brio 4K](https://www.logitech.com/en-gb/products/webcams/brio-4k-hdr-webcam.960-001106.html) | 成本低、易部署；通常为滚动快门，快速手部运动可能变形。 |
| 正式 RGB 基线 | USB3 全局快门工业相机，1080p30/60 | 优先选择可锁定曝光、增益、白平衡和焦距，且能提供硬件时间戳的型号。 |
| 后续 RGB-D | [Orbbec Gemini 335L 系列](https://www.orbbec.com/products/stereo-vision-camera/gemini-335/)或等价同步 RGB-D 相机 | 用于真实深度、多视角/深度扩展；第一版接口预留但不进入默认训练。 |

实验室现有三台结构光相机先探测，不预设采购：

```powershell
python scripts\probe_cameras.py --max-index 8 --width 1920 --height 1080 --fps 30
```

输出 `runs/camera_probe.json`，包含 OpenCV 实测帧率、抖动、分辨率、编码和曝光属性。快门类型、硬件时间戳、RGB/深度同步必须用机身型号页和厂商 SDK 复核；OpenCV 到帧时间不能证明硬件同步。

### 4.2 相机位置

- 主相机位于工位前方偏左或偏右 35–45°。
- 镜头到操作者/装配中心距离 1.2–1.8 m。
- 相机高度 1.4–1.7 m，向下俯角 20–35°。
- 画面必须完整包含上半身、双手、工具区和装配区域；手伸到边缘时仍留至少 10% 余量。
- 支架固定在独立三脚架或刚性横梁上，不与有明显振动的工作台共振。
- 多视角第一版采用“分会话录制同一流程”；只有接入厂商硬件同步后，才把多机画面视为同步样本。

### 4.3 视频采集标准

- 原始交付：MP4，目标 H.264，恒定 30 fps，1920×1080。短促卡扣/敲击动作可采 60 fps，之后派生 30 fps 训练文件。
- 锁定焦距、曝光、增益和白平衡；每次会话开始放置灰卡/色卡并录 5 秒。
- 建议快门 1/100–1/250 秒。若画面欠曝，先增加照明，不优先提高增益。
- 工位照度 500–1000 lux，避免手部强反光、逆光和深阴影；中国大陆 50 Hz 供电环境启用 50 Hz 防闪烁。
- 每个会话先录 10 秒空工位，再录正常操作；同时保留真实过渡、拿错物体、动作中止等负例。
- 不在文件名和元数据保存姓名、学号、手机号。使用如 `S001` 的匿名主体 ID。
- `collect` 若系统 OpenCV 缺少 H.264 编码器会回退 `mp4v`，`preprocess` 仍会用 FFmpeg 生成 H.264 恒帧率派生文件，并保留原始视频。

## 5. 动作词表与边界

首版固定九类。标注员必须依据可观察的运动/目标状态，不依据主观意图猜测：

| ID | 标签 | 开始边界 | 结束边界 | 常见混淆 |
|---:|---|---|---|---|
| 0 | `background` 背景/过渡 | 无明确装配目的的静止、等待或过渡 | 下一有目的动作开始 | 检查结果 |
| 1 | `pick_part` 取零件 | 手离开静止状态并朝零件移动 | 零件稳定拿起并离开原位 | 取工具、放置 |
| 2 | `place_part` 放置零件 | 持件手朝目标区域移动 | 零件接触目标且手释放/停止支撑 | 取零件、对齐 |
| 3 | `pick_tool` 取工具 | 手朝工具区移动 | 工具稳定拿起并离开原位 | 取零件 |
| 4 | `align_part` 对齐零件 | 两对象接近并调整相对位姿 | 达到可插接/紧固状态 | 放置、插接 |
| 5 | `insert_part` 插接零件 | 已对齐零件沿接口方向运动 | 达到目标深度或释放 | 对齐、按卡扣 |
| 6 | `tighten_screw` 拧紧螺丝 | 工具接触紧固件并连续驱动 | 驱动停止且工具离开/扭矩完成 | 取工具、检查 |
| 7 | `press_clip` 按压卡扣 | 手指/工具对卡扣施加明确压力 | 锁止且压力释放 | 插接 |
| 8 | `inspect_result` 检查结果 | 有目的地观察、触摸或晃动成品 | 检查停止并转入下一操作/静止 | 背景、对齐 |

精确定义以 `configs/labels.yaml` 为机器可读单一事实源。动作之间的空隙标为 `background`。推理中的 `unknown` 是低置信度拒识状态，不是训练类别，也不能改写为 `background`。

建议选取能产生明显时空差异、又覆盖真实流程的动作：取零件、放置零件、取工具、对齐、插接、拧紧、按压卡扣、结果检查。若具体产品没有卡扣，可将其替换为该产品高频且边界可观察的动作，但必须重新冻结标签文件和全量复核标注，不能在同一数据集中改变标签语义。

## 6. 采集规模和主体划分

### 6.1 流程试采

- 4 人；每个有效动作每人 10 次；主视角。
- 除独立动作外，每人录制至少 3 个完整连续装配流程。
- 目的仅为跑通采集、标注、训练和推理，不据此宣称跨人员泛化。

### 6.2 正式基线

- 至少 10 人。
- 每类、每人、每视角至少 20 次，其中至少 5 次位于连续流程中。
- 正面、左前 45°、右前 45°分会话采集；预计不少于 4,800 个有效动作片段。
- 按人员固定 6/2/2 划分训练/验证/测试。一个人的所有会话、视角和片段只能属于同一划分。
- 不足 8 人时使用留一主体交叉验证（LOSO），逐人作为测试集并报告各折结果和均值，不宣称稳定跨人员泛化。

划分写在 `splits.csv`，校验器会拒绝重复主体或未知划分。不要按视频片段随机划分，这会让同一操作者同时出现在训练和测试中，造成主体泄漏。

## 7. 元数据与标注格式

`data/metadata/videos.csv`：

```text
video_id,path,subject_id,session_id,take_id,camera_id,view,lighting,occlusion,fps,width,height,duration_s,sha256
```

`data/metadata/segments.csv`：

```text
video_id,start_s,end_s,label,hand,object,tool,quality
```

`data/metadata/splits.csv`：

```text
subject_id,split
```

约束：

- 时间单位为秒，`start_s` 包含，`end_s` 不包含；同一视频中的片段不得重叠。
- `label` 必须来自 `labels.yaml`；`quality` 建议使用 `ok/blurred/occluded/boundary_uncertain`。
- `path` 可为相对 `data/` 的路径或绝对路径；发布数据集时改为相对路径。
- `sha256` 用于检测文件损坏和重复采集。正式冻结数据集时必须填写并执行 `--verify-hashes`。
- 原始视频设为只读。所有转码、姿态缓存和训练索引写入 `data/processed/`。

采集命令示例：

```powershell
assembly-motion collect --subject-id S001 --session-id S001_20260813_A `
  --camera 0 --camera-id CAM_MAIN --view left45 --lighting normal --occlusion none
```

数据校验：

```powershell
assembly-motion validate-data --config configs\base.yaml --verify-hashes
```

校验内容包括视频可读性、声明/实际时长、重复 `video_id`、重复 SHA256、标注越界、片段重叠、非法标签、类别数量、缺失主体和主体泄漏。报告默认保存为 `runs/data_validation.json`。

## 8. 视频预处理

正常流程：

```powershell
assembly-motion preprocess --config configs\mvit_v2_s.yaml
```

它会：

1. 用 FFmpeg 将原视频派生为恒定 30 fps、1920×1080、H.264/YUV420p；保持宽高比并补边，不拉伸画面。
2. 复核输出帧率。
3. 根据 `segments.csv` 和 `splits.csv` 生成 `data/processed/clips.csv`。
4. 保留每个片段的绝对视频路径、起止时间、匿名主体、split、标签和标签 ID。

输入已经满足格式、或在没有 FFmpeg 的测试环境中，可只建索引：

```powershell
assembly-motion preprocess --config configs\base.yaml --no-transcode
```

姿态基线需先安装 MediaPipe，并生成 60 帧姿态缓存：

```powershell
assembly-motion preprocess --config configs\pose_tcn.yaml --no-transcode --pose
```

姿态缓存保存 33 个身体点和双手各 21 个点；每点包括 `x/y/z/visibility`，再拼接 `observed` 掩码供 TCN 使用。这里只把 `z` 当单目相对量。

训练阶段默认做：时序起点扰动、0.8–1.2 倍速度采样、轻度亮度/对比度/饱和度、模糊、局部遮挡和 ROI 抖动。水平翻转默认关闭，避免左右手、工位布局和工具方向语义被破坏。

## 9. 模型档位与计算配置

| 配置 | 输入 | 默认批量/累积 | 建议平台 | 定位 |
|---|---:|---:|---|---|
| `pose_tcn` | 60×75×5 姿态 | 32/1 | CPU、集显 | 消融和轻量基线；不承担精细动作主识别。 |
| `mc3_18` | 16×112 RGB | 8/1 | GTX/RTX、低性能 GPU | 快速试验、ONNX 和低延迟部署。 |
| `mvit_v2_s` | 16×224 RGB | 2/4 | RTX 4060 8 GB | 默认模型，使用 TorchVision Kinetics 预训练权重。 |
| `videomaev2_small` | 32×224 RGB | 1/8 | 更高性能 GPU / 研究 | 可选精度路线，启用梯度检查点；必须实证优于默认模型。 |

MViT V2 Small 的官方 TorchVision 权重约 34.5M 参数、64.2 GFLOPs，模型表见 [TorchVision 官方文档](https://docs.pytorch.org/vision/stable/models.html)。这些是官方模型规格，不等于本项目上的识别精度。

RTX 4060 默认启用 AMP。若显存不足，程序会明确报错并建议降低 `train.batch_size`；不会静默改变分辨率或帧数。可这样覆盖：

```powershell
assembly-motion train --config configs\mvit_v2_s.yaml `
  --set train.batch_size=1 --set train.gradient_accumulation=8
```

### VideoMAE V2 可选安装

```powershell
git clone https://github.com/OpenGVLab/VideoMAEv2.git external\VideoMAEv2
assembly-motion train --config configs\videomaev2_small.yaml `
  --set model.videomaev2_checkpoint='D:\weights\videomaev2_small.pth'
```

该适配器从本地官方仓库加载 `vit_small_patch16_224`，并要求显式提供检查点，防止无意中从随机权重训练。采用检查点前须单独核对上游代码和权重许可；商业场景不能默认直接采用。

## 10. 训练、断点恢复与评估

### 10.1 训练

```powershell
assembly-motion train --config configs\mvit_v2_s.yaml --run-name mvit_baseline_v1
```

默认策略：

- Kinetics 预训练；前 5 轮冻结主干，仅训练分类头，之后全量微调。
- AdamW；主干学习率 `1e-4`，分类头 `1e-3`，权重衰减 `0.05`。
- 5 轮 warmup + 余弦退火；总计 50 轮；标签平滑 `0.1`。
- 以验证集 Macro-F1 保存最佳模型，10 轮无提升早停。
- 最佳模型完成温度缩放；低置信阈值也只用验证集选择。

每个 `runs/<run_name>/` 包含：

```text
best.pt                 最佳检查点
last.pt                 最后一轮检查点
config.yaml             完整运行配置
labels.yaml             冻结的类别映射
environment.json        Python/PyTorch/CUDA/GPU 环境
history.json            逐轮损失和 Macro-F1
best_val_metrics.json   验证指标
*_confusion.csv/png     混淆矩阵
calibration.json        温度和拒识阈值
tensorboard/            训练日志（已安装 TensorBoard 时）
```

断点恢复：

```powershell
assembly-motion train --config configs\mvit_v2_s.yaml `
  --set train.resume='D:\research_project\assembly_motion\runs\mvit_baseline_v1\last.pt' `
  --run-name mvit_baseline_v1_resume
```

### 10.2 主体隔离测试

```powershell
assembly-motion evaluate --config configs\mvit_v2_s.yaml `
  --checkpoint runs\mvit_baseline_v1\best.pt --split test --output runs\mvit_baseline_v1\test
```

核心报告为测试集 Macro-F1，同时输出 Accuracy、Balanced Accuracy、逐类 Precision/Recall/F1、混淆矩阵、窗口吞吐和延迟。连续视频还应使用 `infer-video` 的时间轴与人工标注计算帧级 F1、片段 F1@IoU=0.5 和边界误差；`assembly_motion.metrics.segment_metrics` 已提供标准片段匹配函数。

完整连续视频评估可直接执行：

```powershell
assembly-motion evaluate --config configs\mvit_v2_s.yaml `
  --timeline-json runs\full_process\full_process_timeline.json `
  --video-id full_process_001 --sample-fps 30 `
  --output runs\full_process\evaluation
```

该模式读取配置中的人工 `segments.csv`，输出帧级 Macro-F1/Balanced Accuracy、片段 F1@IoU=0.5 和匹配片段边界 MAE。

不要在测试集上调动作阈值、EMA、最短片段或融合权重。RGB/姿态晚期融合必须先分别完成温度校准，再在验证集搜索权重，并证明互补后才启用；本仓库没有硬编码融合权重。

## 11. 完整视频识别

```powershell
assembly-motion infer-video --config configs\mvit_v2_s.yaml `
  --checkpoint runs\mvit_baseline_v1\best.pt `
  --input D:\assembly_videos\full_process.mp4 `
  --output runs\full_process --save-windows
```

输出：

- `full_process_annotated.mp4`：逐帧叠加当前动作和置信度。
- `full_process_segments.csv`：`start_s/end_s/label/confidence/window_count`。
- `full_process_timeline.json`：模型、校准参数、时间段和可选逐窗口概率。

离线识别采用 2 秒缓冲、每 0.5 秒更新一次。窗口概率先做 EMA，再使用验证集校准阈值；低于阈值输出 `unknown`。短于 0.75 秒的非背景动作被拒识，同一动作被不超过 0.5 秒的 `unknown/background` 间隔分开时会合并。

OpenCV 的内置字体主要显示英文标签；CSV/JSON 保留机器标签，可由上层界面根据 `labels.yaml` 映射成中文。

## 12. 实时摄像头识别

```powershell
assembly-motion infer-camera --config configs\mvit_v2_s.yaml `
  --checkpoint runs\mvit_baseline_v1\best.pt --camera 0
```

界面显示动作、置信度、显示 FPS 和单窗口推理延迟，按 `Q` 退出。采集侧维护两秒环形缓冲，只把最新采样窗口送入容量受限的推理队列；推理落后时丢弃旧窗口，不让画面累积延迟。

用录制视频模拟摄像头、进行自动测试：

```powershell
assembly-motion infer-camera --config configs\mc3_18.yaml `
  --checkpoint runs\mc3_baseline\best.pt `
  --video-source data\synthetic\synthetic_test.mp4 --headless --max-seconds 5
```

实时部署时，先在目标笔记本用 `benchmark` 测量，不只看训练 GPU 的速度。

## 13. 基准测试与 ONNX 导出

RTX 4060 前向、反向和显存验收：

```powershell
assembly-motion benchmark --config configs\mvit_v2_s.yaml `
  --set train.batch_size=1 --output runs\benchmark_mvit_4060.json
```

只测推理：

```powershell
assembly-motion benchmark --config configs\mc3_18.yaml `
  --inference-only --output runs\benchmark_mc3.json
```

JSON 包含批量、输入形状、AMP、GPU 型号、单批/单窗口延迟、吞吐量和峰值显存。RTX 4060 8 GB 的验收条件是默认 MViT 输入在 AMP、批量至少 1 时能完成前向、反向和推理，峰值分配显存低于可用显存；结果以本机实测 JSON 为准。

导出轻量模型：

```powershell
assembly-motion export --config configs\mc3_18.yaml `
  --checkpoint runs\mc3_baseline\best.pt --output runs\mc3_baseline\model.onnx
```

默认只允许 `mc3_18` 和 `pose_tcn` 导出 ONNX。MViT 和 VideoMAE V2 默认保留 PyTorch FP16 推理，避免未经验证的算子转换造成精度或性能回退。

## 14. 合成烟雾测试与自动测试

生成三名匿名“合成主体”、九类彩色几何动作视频：

```powershell
python scripts\make_synthetic_dataset.py
assembly-motion validate-data --config configs\synthetic_smoke.yaml
assembly-motion preprocess --config configs\synthetic_smoke.yaml --no-transcode
```

运行单元测试：

```powershell
pytest -q -m "not integration"
```

端到端测试执行“校验 → 预处理 → 单轮训练 → 测试评估 → 离线推理”，并验证 MP4、CSV、JSON 均可读取：

```powershell
pytest -q -m integration
```

合成数据只验证工程连通性，不能用来报告真实装配动作精度。预训练权重首次下载需要网络；`configs/synthetic_smoke.yaml` 已关闭预训练下载。

## 15. 常见故障

### 找不到 FFmpeg 或 TorchCodec 无法加载

确认 `ffmpeg.exe`、`ffprobe.exe` 和 FFmpeg 共享库所在目录均在 `PATH`，并重启 PowerShell。然后检查 PyTorch/TorchCodec 的版本对应关系。临时可用 OpenCV 解码，但正式训练仍建议修复 TorchCodec/FFmpeg。

### OpenCV 无法用 H.264 录制

`collect` 会尝试 `avc1`，失败后回退 `mp4v`。不要覆盖原文件；运行 `preprocess` 生成 H.264 恒帧率派生文件。

### CUDA 可用但训练显存不足

先把 MViT `batch_size` 从 2 改为 1，并把梯度累积从 4 改为 8。不要同时改变帧数或分辨率，否则不是同一实验。关闭占用显存的浏览器、游戏和其他训练进程后重新运行 `benchmark`。

### Windows DataLoader 卡住

先使用 `--set data.num_workers=0` 验证。确认训练入口通过命令行启动而不是从未受保护的交互脚本启动。机械硬盘或 USB 移动盘会显著降低随机读性能，派生视频建议放 NVMe SSD。

### 训练很好、跨人员测试很差

检查 `splits.csv` 是否严格按主体隔离，工具/服装/背景是否与主体绑定，以及样本是否只包含单一视角。增加主体和连续流程负例，优先于继续增大模型。

### `unknown` 太多或误报太多

不要在测试视频上直接改阈值。使用新的主体隔离验证集重新拟合温度和阈值，并联合检查类别不平衡、动作边界和训练/推理视角差异。

## 16. 隐私、数据与权重许可

- 采集前取得书面知情同意，明确用途、保存期限、访问权限、公开范围和撤回流程。
- 数据公开前使用匿名主体 ID；删除文件名、容器元数据和表格中的姓名、学号、联系方式。
- 根据研究目标制定人脸处理策略。公开动作数据通常应进行人脸模糊或裁切，但需确认不会遮挡手部/头部姿态研究变量。
- 原视频、身份映射表和公开派生数据分开加密保存；身份映射表不进入本仓库。
- TorchVision 预训练权重、MediaPipe、VideoMAE V2 代码和每个外部检查点均有独立许可。发布模型或用于商业环境前逐项核对；尤其不能因为代码可下载就推定权重可商用。

## 17. 第一版之外的扩展接口

- 多视角：在 `videos.csv` 中已有 `camera_id/view`；同步系统还需新增硬件时间戳和同步组 ID。
- RGB-D：保持 RGB 分类主干，新增独立深度分支并在校准后做验证集驱动融合。
- 多人：在动作分类前增加人员跟踪和 person-centric ROI；当前版本明确不支持多人同时操作。
- 工具/零件检测：可增加 YOLO 检测分支，为时序模型提供 ROI 或对象状态，但不替代动作分类器。
- 工序约束：可在动作概率之后增加有限状态机/工艺图，报告“识别动作”和“工序状态”两个独立结果，避免把工艺先验伪装成视觉精度。

## 18. 许可证

本仓库自编代码采用 MIT 许可（见 `LICENSE`）。数据、真实人物视频、外部源码和预训练权重不包含在该许可中。
