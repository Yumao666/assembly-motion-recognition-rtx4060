# 人体装配动作识别

面向 Windows 和 RTX 4060 笔记本的装配动作识别工程，支持视频采集、数据校验、预处理、训练、评估、完整视频识别和实时摄像头识别。

第一版范围：单人、固定工位、单路 RGB、任一时刻一个主动作。当前没有真实装配训练数据，仓库中的合成视频和烟雾权重仅验证工程可运行，不能代表真实识别精度。

## 1. 模型

| 模型 | 输入 | 用途 |
|---|---|---|
| `mvit_v2_s` | 16帧，224×224 | RTX 4060默认模型，兼顾精度和速度 |
| `mc3_18` | 16帧，112×112 | 轻量模型、快速实验、ONNX导出 |
| `pose_tcn` | 60帧身体与双手关键点 | CPU和姿态消融基线 |
| `videomaev2_small` | 32帧，224×224 | 可选高精度研究模型，需官方源码和检查点 |

默认采用Kinetics预训练的MViT V2 Small。RTX 4060实测：batch 2、AMP前向和反向峰值显存约2.54 GiB；batch 1纯模型推理约38.7 ms/窗口。实际端到端速度取决于视频解码和摄像头。

九类动作定义在 `configs/labels.yaml`：背景/过渡、取零件、放置零件、取工具、对齐零件、插接零件、拧紧螺丝、按压卡扣、检查结果。低置信结果输出`unknown`，它不是训练类别。

## 2. Windows安装

要求：

- Windows 10/11 64位
- **Python 3.11 64位**
- NVIDIA驱动支持CUDA 12.8
- FFmpeg **7.1.1 Shared**

安装Python 3.11：

```powershell
winget install --id Python.Python.3.11 --exact
```

关闭并重新打开PowerShell，然后在项目根目录执行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1 -InstallFFmpeg
.\.venv\Scripts\Activate.ps1
assembly-motion --help
```

脚本使用以下命令精确安装FFmpeg 7.1.1：

```powershell
winget install --id Gyan.FFmpeg.Shared --exact --version 7.1.1
```

只检查环境、不安装：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1 -CheckOnly
```

如果已有`.venv`不是Python 3.11，脚本会停止。确认其中没有需要保留的内容后，删除或重命名`.venv`，再重新运行安装脚本。

可选功能：

```powershell
# MediaPipe姿态基线
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1 -WithPose

# VideoMAE V2研究依赖
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1 -WithVideoMAEV2
```

## 3. 数据采集

推荐1080p、恒定30 fps、H.264 MP4；快速卡扣动作可先采60 fps。锁定曝光、白平衡和焦距，快门建议1/100–1/250秒，照度500–1000 lux。

主相机位于工位前方偏转35–45°，距离1.2–1.8 m，高度1.4–1.7 m，俯角20–35°。画面应完整包含上半身、双手、工具区和装配区。

正式基线建议至少10人，每类每人每视角20次，按人员6/2/2划分训练、验证和测试。同一人的所有视频只能属于一个split。

摄像头探测：

```powershell
python scripts\probe_cameras.py --max-index 8
```

视频采集：

```powershell
assembly-motion collect --subject-id S001 --session-id S001_A --camera 0 --view left45
```

元数据格式见`examples/metadata/`：

- `videos.csv`：视频、匿名主体、会话、视角、帧率、尺寸、时长和SHA256。
- `segments.csv`：动作起止时间、标签、手、对象、工具和质量。
- `splits.csv`：按`subject_id`固定train/val/test。

原始视频保存在`data/raw/`并保持只读；不要在文件名和元数据中记录姓名、学号或联系方式。

## 4. 校验与预处理

```powershell
assembly-motion validate-data --config configs\mvit_v2_s.yaml --verify-hashes
assembly-motion preprocess --config configs\mvit_v2_s.yaml
```

校验器检查损坏视频、重复文件、非法标签、标注越界、片段重叠和主体泄漏。预处理使用FFmpeg生成恒定帧率派生视频和`clips.csv`，不会覆盖原视频。

姿态缓存：

```powershell
assembly-motion preprocess --config configs\pose_tcn.yaml --no-transcode --pose
```

## 5. 训练与评估

```powershell
assembly-motion train --config configs\mvit_v2_s.yaml --run-name baseline_v1

assembly-motion evaluate --config configs\mvit_v2_s.yaml `
  --checkpoint runs\baseline_v1\best.pt --split test `
  --output runs\baseline_v1\test
```

默认训练策略：前5轮冻结主干，然后全量微调；AdamW；主干学习率`1e-4`、分类头`1e-3`；AMP、标签平滑、余弦退火和早停。主要指标为主体隔离测试集Macro-F1，并输出逐类指标和混淆矩阵。

断点恢复：

```powershell
assembly-motion train --config configs\mvit_v2_s.yaml `
  --set train.resume='D:\path\to\last.pt' --run-name baseline_resume
```

RTX 4060基准测试：

```powershell
assembly-motion benchmark --config configs\mvit_v2_s.yaml `
  --set model.pretrained=false --set train.batch_size=1 `
  --output runs\benchmark.json
```

## 6. 视频与实时识别

完整视频：

```powershell
assembly-motion infer-video --config configs\mvit_v2_s.yaml `
  --checkpoint runs\baseline_v1\best.pt `
  --input D:\videos\assembly.mp4 --output runs\inference
```

输出标注MP4、动作片段CSV和时间轴JSON。

实时摄像头：

```powershell
assembly-motion infer-camera --config configs\mvit_v2_s.yaml `
  --checkpoint runs\baseline_v1\best.pt --camera 0
```

实时入口使用采集、推理、显示三个执行单元和有界最新窗口队列。GPU落后时丢弃旧任务，避免延迟持续累积。

MC3或姿态模型导出ONNX：

```powershell
assembly-motion export --config configs\mc3_18.yaml `
  --checkpoint runs\mc3\best.pt --output runs\mc3\model.onnx
```

## 7. 测试

```powershell
python scripts\make_synthetic_dataset.py
assembly-motion validate-data --config configs\synthetic_smoke.yaml
assembly-motion preprocess --config configs\synthetic_smoke.yaml --no-transcode
python -m ruff check src tests scripts
python -m pytest -q
```

合成数据不含真人信息，只用于验证“校验→预处理→训练→评估→推理”链路。

## 8. 重要限制

- 不把MediaPipe单目`z`当作真实深度。
- YOLO可用于检测人、手、工具和零件，但不替代时序动作分类器。
- RGB与RGB提取的姿态称为双流；接入RGB-D后才称多模态。
- 不在测试集调整阈值、平滑或融合权重。
- VideoMAE V2是否优于MViT必须由自建验证集证明，并需核对上游权重许可。

更严格的开发约束和新对话复用说明见`AGENTS.md`。代码采用MIT许可，真实视频、数据和外部权重不包含在该许可中。
