# 人体装配动作识别

面向 Windows 和 RTX 4060 笔记本的人机协作装配动作识别工程，支持视频采集、数据校验、预处理、训练、评估、完整视频识别、实时摄像头识别和下游机器人事件输出。

当前工程版本为`1.0.0`。最新验收分为三层：仓库合成烟雾测试、手机小样本工程试跑、12名主体的正式MC3/MViT实验。三层产物与结论不得混用。

第一版范围：单人、固定工位、单路 RGB、任一时刻一个主动作。当前没有真实装配训练数据，仓库中的合成视频和烟雾权重仅验证工程可运行，不能代表真实识别精度。

当前尚未发布正式真实数据权重。手机试跑检查点只用于验证工程，不作为公开精度结论。

两条推荐路径：

1. 获取公开权重并验证：见[权重打包与下载](docs/MODEL_RELEASE.md)。
2. 自己采集并训练：见[正式数据集与训练流程](docs/FORMAL_TRAINING.md)。

手机小验证集检查点若包含过度锐化的温度参数，可用`--set inference.calibration_source=config`做诊断对照；该操作不会改写检查点，也不能替代重新采集正式验证集。

## 本地Web工作台

Web工作台依赖已包含在项目默认安装中，无需单独执行`pip install fastapi`。首次安装或更新代码后执行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\setup_windows.ps1 -InstallFFmpeg
.\.venv\Scripts\Activate.ps1
```

安装脚本会安装并检查`FastAPI`、`Uvicorn Standard`、`python-multipart`和`websockets`。它们分别用于Web API、HTTP/WebSocket服务、视频表单上传和摄像头实时推理通信；OpenCV、PyTorch、TorchVision和TorchCodec仍用于视频处理与本地CPU/GPU推理。

启动网站：

```powershell
assembly-motion web
```

浏览器将打开 `http://127.0.0.1:8000`。工作台支持训练视频上传和主体隔离划分、嵌入式时间轴标注、模型选择、后台训练日志、测试视频精度验证，以及调用浏览器摄像头在本地CPU/GPU实时识别动作。网页中的MC3/MViT入口明确属于全画面快速基线；当前网页尚未提供固定工位ROI校准和导入，因此正式ROI训练必须使用后文的命令行本地配置。

如果不希望自动打开浏览器：

```powershell
assembly-motion web --no-browser
```

依赖自检：

```powershell
python -c "import fastapi,multipart,uvicorn,websockets; from assembly_motion.web.app import create_app; print(create_app().title)"
```

视频、标注、模型和推理结果只保存在本机的`data/web/`与`runs/web/`，不会发送至外部服务器。出于隐私和检查点安全考虑，服务只允许绑定`127.0.0.1`或`localhost`。

## 1. 模型

| 模型 | 输入 | 用途 |
|---|---|---|
| `mvit_v2_s_workzone` | 16帧，224×224 | RTX 4060正式默认模型，固定工位ROI |
| `mc3_18_workzone` | 16帧，112×112 | 数据和超参数快速实验、ROI消融、ONNX导出 |
| `mvit_v2_s` / `mc3_18` | 16帧，全画面 | 与工位ROI模型对照，不作为正式首选配置 |
| `pose_tcn` | 60帧身体与双手关键点 | CPU和姿态消融基线 |
| `videomaev2_small` | 32帧，224×224 | 可选高精度研究模型，需官方源码和检查点 |

默认采用Kinetics预训练的MViT V2 Small。全画面配置用于对照，推荐的`mvit_v2_s_workzone.yaml`先裁剪固定工位操作区，使224×224输入包含更多手部、零件接口和柔性件细节。RTX 4060全画面基准实测：batch 2、AMP前向和反向峰值显存约2.54 GiB；ROI不会改变模型输入尺寸，仍需在本机重新运行benchmark验收。

连续推理同时输出两层结果：`candidate`是当前窗口的即时判断，低于阈值立即变为`unknown`；`stable`经过EMA、最短持续时间和短缺口桥接，用于最终片段、完成事件与机器人协调。`candidate_transition`表示新类别尚在确认，`bridging_short_gap`表示短暂低置信期间仍保留上一稳定动作。界面观察可以看candidate，机器人只能消费stable完成事件。

版本3六类动作定义在 `configs/labels.yaml`：背景/过渡、取零件、对齐并装合零件、布置柔性件、放下零件、确认就绪。五个有效动作的固定顺序为`pick_part → align_and_join_part → route_flexible_part → place_part → confirm_ready`。实际装配中，对齐通常连续过渡到插入、卡合或按压，难以稳定定义中间边界，因此合并为`align_and_join_part`；布线结束只表示停止主动引导柔性件，组件仍可由手支撑，随后把组件放到指定位置并完全释放才标为`place_part`；双手退出主要操作区之后，右手开始约定的张掌动作才进入`confirm_ready`。低置信结果输出`unknown`，它不是训练类别。旧九类及版本2六类标注和检查点均不兼容，必须按新边界重新标注并训练。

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

检查完整时返回退出码0；缺少`.venv`或FFmpeg时返回退出码2并列出缺失项。已有有效的Python 3.11 `.venv`可以直接复用，不再强制要求系统级`py -3.11`仍然可用。

如果已有`.venv`不是Python 3.11，脚本会停止。确认其中没有需要保留的内容后，删除或重命名`.venv`，再重新运行安装脚本。

可选功能：

```powershell
# MediaPipe姿态基线
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1 -WithPose

# VideoMAE V2研究依赖
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1 -WithVideoMAEV2
```

## 3. 数据采集

统一使用1080p、恒定30 fps、H.264 MP4。锁定曝光、白平衡和焦距，快门建议1/100–1/250秒，照度500–1000 lux。模型仍在2秒窗口内均匀取16帧，30 fps是采集与派生视频标准，不表示模型输入60帧。`collect`默认读取配置中的目标帧率和尺寸，并检查摄像头实际接受的格式；若OpenCV没有H.264编码器会明确警告并暂存MP4V，随后由`preprocess`统一转为H.264。

主相机位于工位前方偏转35–45°，距离1.2–1.8 m，高度1.4–1.7 m，俯角20–35°。画面应完整包含上半身、双手、工具区和装配区。

固定示范件建议包含底座、刚性插接件、柔性线束/软带和可由机器人紧固的螺钉。人负责取件、连续完成精细对齐与装合、柔性件布置、放下组件和张掌确认，机器人负责重复紧固、保持定位和搬运。正式基线使用12人、单固定视角、每人20个完整循环，按人员8/2/2划分训练、验证和测试。同一人的所有视频只能属于一个split。

正式采集优先选支持UVC的彩色全局快门相机，如[e-con Systems See3CAM_24CUG](https://www.e-consystems.com/doc-2mp-global-shutter-color-camera.asp)；预算方案可使用[Logitech Brio 4K](https://www.logitech.com/en-us/products/webcams/brio-4k-hdr-webcam.960-001105.html)，但应锁定曝光、白平衡和焦距。采购非UVC工业相机前需确认厂商SDK集成成本。

摄像头探测：

```powershell
python scripts\probe_cameras.py --max-index 5 --stop-after-misses 3 `
  --backend auto --fourcc MJPG --width 1920 --height 1080 --fps 30
```

视频采集：

```powershell
assembly-motion collect --subject-id S001 --session-id S001_A --camera 0 --view left45
```

元数据格式见`examples/metadata/`：

- `videos.csv`：视频、匿名主体、会话、视角、帧率、尺寸、时长和SHA256。
- `segments.csv`：动作起止时间、标签、手、对象、工具和质量。
- `splits.csv`：按`subject_id`固定train/val/test。

不需要手写 `segments.csv`。启动本地可视化标注工具：

```powershell
assembly-motion annotate --config configs\base.yaml `
  --video D:\videos\S001_A_take01.mp4 --video-id S001_A_take01
```

浏览器界面支持播放、逐帧前后移动、拖动时间轴、`I/O`设置动作入点/出点、选择动作、编辑和删除片段，按`Ctrl+S`写入配置指定的`segments.csv`。一套数据集只使用一个汇总`segments.csv`：每行用`video_id`区分来源视频，保存时只替换当前视频的行并保留其他视频，不应为每条视频创建同名CSV。页面保存成功后会同时显示“本视频片段数”和“汇总CSV的视频数/总片段数”。只标注有意义动作即可；预处理会从未标注空白自动抽取背景。普通动作间隙要完整容纳2秒窗口和两侧各0.25秒保护区，因此至少需要2.5秒。`clips.csv`是平衡后的训练索引，不代表所有空隙；全部安全候选及是否选中会写入`background_candidates.csv`。

每次保存前的旧汇总文件会复制到同目录下的`.annotation_backups/`专用文件夹，扩展名为`.csv.bak`；它只是可恢复快照，不是本次标注输出，训练始终读取配置指向的`segments.csv`。主文件采用临时文件加原子替换，避免写入中断留下半个CSV。除非刻意建立另一套独立数据集，不要对每条视频使用不同的`--output`。可用以下命令确认多个视频已经合并：

```powershell
Import-Csv data\metadata_phone_trial\segments.csv |
  Group-Object video_id,label |
  Sort-Object Name |
  Select-Object Count,Name |
  Format-Table -AutoSize
```

当前项目不进行人、手、工具或零件框标注。工位ROI是每个固定相机的一次输入校准，不属于动作标注。

### 工位ROI校准的目的与操作

MViT最终只接收`224×224`画面。如果直接把整幅1080p画面缩小，手指、插接接口和线束会占很少像素。工位ROI会先从每一帧裁出固定操作区域，再缩放为模型输入尺寸，从而减少人脸、墙面和无关背景，同时保留更多手—物交互细节。它是整段视频共用的一个矩形，不是逐动作跟踪框，不修改原视频，也不生成`boxes.csv`。

对手机试拍视频执行：

```powershell
assembly-motion calibrate-workzone --config configs\mc3_18_workzone.yaml `
  --video data\raw\phone_trial\phone_S001_train.mp4 `
  --output configs\phone_trial_calibrated.local.yaml
```

命令现在不会默认使用第一帧。省略`--time`时会先打开代表帧选择器，并从视频中点开始：

1. 拖动窗口底部的`frame`滑块浏览整段视频。
2. 按`A/D`后退/前进约1秒，按`J/L`后退/前进1帧。
3. 优先选择双手展开、装配接口清楚且柔性件路径可见的时刻；通常布线或放下组件阶段比开头等待帧更合适。
4. 按`Enter`或空格确认代表帧；按`Esc`取消且不写配置。
5. 第二个窗口中按住鼠标左键拖出一个矩形。这个矩形应同时包住左右手可能到达的范围、零件取料区、装配接口、组件放置区和完整线束路径，并在四周保留约5%–10%余量。
6. 按`Enter`或空格确认ROI；按`C`取消选择。有效选择确认后才会写出新的YAML。

如果已从播放器或标注网站确定合适时刻，可跳过代表帧选择器，直接读取例如12.5秒附近的画面：

```powershell
assembly-motion calibrate-workzone --config configs\mc3_18_workzone.yaml `
  --video data\raw\phone_trial\phone_S001_train.mp4 --time 12.5 `
  --output configs\phone_trial_calibrated.local.yaml
```

也可直接校准固定摄像头。程序会持续显示实时预览，工位和双手摆好后再按`Enter`或空格截取代表帧：

```powershell
assembly-motion calibrate-workzone --config configs\mvit_v2_s_workzone.yaml `
  --camera 0 --output configs\my_station.local.yaml
```

输出文件继承`--config`中的模型和数据设置，只覆盖`input.crop_mode: workzone`和归一化的`input.workzone_roi: [x, y, width, height]`。校准完成后，后续`preprocess/train/evaluate/infer-video/infer-camera`必须统一使用输出配置；检查点会记录该ROI并拒绝不一致的推理配置。

同一台固定相机通常只校准一次。相机发生平移、旋转、变焦、横竖屏切换、分辨率或裁切方式变化时必须重新校准；不同视角分别保存配置。ROI过小会截断手部和动作，过大会让手部细节重新变小。不要只框某一时刻手所在的小区域，也不要把人脸和大面积无关背景纳入画面。

原始视频保存在`data/raw/`并保持只读；不要在文件名和元数据中记录姓名、学号或联系方式。

## 4. 校验与预处理

```powershell
assembly-motion validate-data --config configs\my_station.local.yaml --verify-hashes
assembly-motion preprocess --config configs\my_station.local.yaml
```

校验器检查损坏视频、重复文件、非法标签、标注越界、片段重叠、主体泄漏、逐split类别缺失和可用背景窗口。预处理使用FFmpeg生成1080p恒定30 fps派生视频和`clips.csv`，不会覆盖原视频。`sample_source`说明样本来自人工动作、显式背景或自动背景。

正式配置按视频和空隙分层选择背景，默认背景数量上限为单个非背景类别样本数中位数的2倍；合成烟雾配置仍使用比例1以缩短测试时间。

姿态缓存：

```powershell
assembly-motion preprocess --config configs\pose_tcn.yaml --no-transcode --pose
```

## 5. 训练与评估

项目同时保留两种训练入口，它们共用`assembly_motion.training.train_project`训练实现、模型注册表、配置格式和检查点格式：

- 命令行入口`assembly-motion train`适合脚本化实验、断点恢复、批量对照和精确配置覆盖。
- 网页入口`assembly-motion web`适合上传、标注、选择全画面基线模型并查看后台训练任务与日志。

网页训练不会替换或禁用命令行训练。网页后端内部仍按顺序调用命令行的`validate-data`、`preprocess`和`train`，因此网页生成的`best.pt`可供命令行评估/推理，命令行与网页使用相同模型和输入规范时产物格式兼容。网页项目的`clips.csv`和`background_candidates.csv`均保存在各自`data/web/<project_id>/processed/`目录，不与其他网页项目或命令行数据集共用。

```powershell
assembly-motion train --config configs\my_station.local.yaml --run-name baseline_v1

assembly-motion evaluate --config configs\my_station.local.yaml `
  --checkpoint runs\baseline_v1\best.pt --split test `
  --output runs\baseline_v1\test
```

预训练RGB模型默认先冻结主干5轮，再全量微调；随机初始化的`pose_tcn`不冻结主干。优化器采用AdamW，主干学习率`1e-4`、分类头`1e-3`，并启用适用平台上的AMP、标签平滑、余弦退火和早停。主要指标为主体隔离测试集Macro-F1，并输出逐类指标和混淆矩阵。

检查点会锁定标签版本、全画面/工位ROI、2秒窗口、输入帧数和尺寸；评估、推理、恢复训练或导出时配置不一致会直接拒绝加载，不能通过修改配置绕过重新训练。

断点恢复：

```powershell
assembly-motion train --config configs\my_station.local.yaml `
  --set train.resume='D:\path\to\last.pt' --run-name baseline_resume
```

RTX 4060基准测试：

```powershell
assembly-motion benchmark --config configs\my_station.local.yaml `
  --set model.pretrained=false --set train.batch_size=1 `
  --output runs\benchmark.json
```

## 6. 视频与实时识别

完整视频：

```powershell
assembly-motion infer-video --config configs\my_station.local.yaml `
  --checkpoint runs\baseline_v1\best.pt `
  --input D:\videos\assembly.mp4 --output runs\inference
```

输出标注MP4、动作片段CSV、时间轴JSON和动作完成事件JSONL。事件仅在稳定动作结束时生成，`background`和`unknown`不会触发下游任务。

实时摄像头：

```powershell
assembly-motion infer-camera --config configs\my_station.local.yaml `
  --checkpoint runs\baseline_v1\best.pt --camera 0 `
  --backend auto --fourcc MJPG --width 1920 --height 1080 --fps 30 `
  --events-output runs\live_events.jsonl
```

实时入口使用采集、推理、显示三个执行单元和有界最新窗口队列。界面同时显示立即更新的`candidate`和经EMA/持续时间确认的`stable`；低于阈值的candidate为`unknown`，机器人只消费stable完成事件。GPU落后时丢弃旧任务，避免延迟持续累积。

离线推理先按窗口中心生成预测和最终片段，再进行第二遍视频渲染，避免把属于窗口中心的结果画到窗口末端。输出额外包含`*_windows.csv`，可区分候选、稳定结果及预测实际可用时间。

命令行`infer-camera`是当前经过端到端测试的实时主入口。网页摄像头入口目前属于交互预览功能，只提供窗口级EMA和拒识结果，尚未接入命令行入口的完整时序状态机、动作完成事件和有界三线程调度，因此不能作为机器人联调验收入口。

用模拟消费者检查下游人机协作逻辑：

```powershell
assembly-motion robot-sim --events runs\inference\assembly_events.jsonl `
  --workflow configs\hrc_workflow.yaml --output runs\robot_requests.jsonl
```

`align_and_join_part`完成会产生模拟`tighten_fasteners`请求，`confirm_ready`完成会产生模拟`transfer_workpiece`请求。顺序异常只输出`workflow_warning`。这些消息不得直接驱动真实机器人，实际系统仍需安全控制器、互锁和工作区检测。

需要等待机器人完成确认的连续工作流见[HRC事件协议](docs/HRC.md)。摄像头fallback和警告排查见[Windows摄像头指南](docs/CAMERA.md)。

MC3或姿态模型导出ONNX：

```powershell
assembly-motion export --config configs\station_mc3.local.yaml `
  --checkpoint runs\mc3\best.pt --output runs\mc3\model.onnx
```

## 7. 公开权重

安装脚本默认安装`Safetensors`和`huggingface_hub`。正式训练完成后使用：

```powershell
assembly-motion package-weights --checkpoint runs\RUN\best.pt `
  --metrics runs\RUN\test\test_metrics.json --version v1.0.0 `
  --output dist_weights\MODEL_v1.0.0

assembly-motion download-weights --repo-id ACCOUNT/REPOSITORY `
  --revision v1.0.0 --output weights\MODEL_v1.0.0
```

公开包不包含优化器和本地数据路径，并使用SHA256校验。详细上传、模型卡和验证命令见[模型发布说明](docs/MODEL_RELEASE.md)。

## 8. 最新测试流程

详细的本机手机试跑步骤保存在被Git忽略的`TEST_STEPS.local.md`。通用且必须提交维护的验收顺序如下。

### 8.1 环境、静态检查与合成端到端测试

```powershell
.\.venv\Scripts\Activate.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\scripts\setup_windows.ps1 -CheckOnly
assembly-motion --version

python scripts\make_synthetic_dataset.py
assembly-motion validate-data --config configs\synthetic_smoke.yaml
assembly-motion preprocess --config configs\synthetic_smoke.yaml --no-transcode

python -m ruff check --no-cache src tests scripts
python -m pytest -q -p no:cacheprovider
python -m pytest -q -m integration -p no:cacheprovider
```

当前版本应显示`assembly-motion 1.0.0`。从旧提交拉取新版本后若仍显示旧版本，重新运行`setup_windows.ps1`；只需刷新已安装的本地包元数据时可执行`python -m pip install -e . --no-deps`。

合成数据不含真人信息，只验证“校验→预处理→训练→评估→离线推理→模拟摄像头→机器人模拟”能完整运行；合成准确率不能作为真实精度。

### 8.2 正式数据索引验收

先用正式固定相机生成本地ROI配置，之后所有命令必须使用同一配置：

```powershell
assembly-motion calibrate-workzone `
  --config configs\formal_mc3_18_workzone.yaml `
  --video data\raw\formal\REPRESENTATIVE.mp4 --time 12.5 `
  --output configs\station_mc3.local.yaml

assembly-motion validate-data --config configs\station_mc3.local.yaml `
  --verify-hashes --report runs\formal_mc3\data_validation.json
assembly-motion preprocess --config configs\station_mc3.local.yaml
```

必须检查：主体严格按8/2/2隔离；train和val六类齐全；`clips.csv`中背景来源合理；`background_candidates.csv`按split、视频和空隙轮询选中，且背景窗口不越过0.25秒保护区。手机小样本只用于熟悉流程，不替代正式数据验收。

### 8.3 先MC3、后MViT

```powershell
assembly-motion train --config configs\station_mc3.local.yaml `
  --run-name formal_mc3_roi_seed42
assembly-motion evaluate --config configs\station_mc3.local.yaml `
  --checkpoint runs\formal_mc3\formal_mc3_roi_seed42\best.pt `
  --split test --output runs\formal_mc3\formal_mc3_roi_seed42\test
assembly-motion benchmark --config configs\station_mc3.local.yaml `
  --set model.pretrained=false --set train.batch_size=1 `
  --output runs\formal_mc3\formal_mc3_roi_seed42\benchmark.json
```

MC3用于验证数据、ROI、背景比例和时序参数。固定参数后，使用同一固定相机和相同矩形为MViT生成配置：

```powershell
assembly-motion calibrate-workzone `
  --config configs\formal_mvit_v2_s_workzone.yaml `
  --video data\raw\formal\REPRESENTATIVE.mp4 --time 12.5 `
  --output configs\station_mvit.local.yaml

assembly-motion train --config configs\station_mvit.local.yaml `
  --run-name formal_mvit_seed42
```

比较`station_mc3.local.yaml`和`station_mvit.local.yaml`中的`input.workzone_roi`，必须一致。仓库工作区配置内的ROI只是界面演示值，不是正式相机校准结果。MViT按50轮、batch 2、梯度累积4训练；最终固定配置运行3个随机种子并报告均值和标准差，测试主体只评估一次，不参与阈值、EMA或最短片段调节。

### 8.4 连续视频、拒识和HRC验收

```powershell
assembly-motion infer-video --config configs\station_mvit.local.yaml `
  --checkpoint runs\formal_mvit\RUN\best.pt `
  --input data\raw\formal\CONTINUOUS_TEST.mp4 `
  --output runs\formal_mvit\RUN\infer --save-windows

assembly-motion evaluate --config configs\station_mvit.local.yaml `
  --timeline-json runs\formal_mvit\RUN\infer\CONTINUOUS_TEST_timeline.json `
  --video-id CONTINUOUS_TEST --sample-fps 30 `
  --output runs\formal_mvit\RUN\timeline_test

assembly-motion robot-sim `
  --events runs\formal_mvit\RUN\infer\CONTINUOUS_TEST_events.jsonl `
  --workflow configs\hrc_workflow.yaml `
  --output runs\formal_mvit\RUN\robot_requests.jsonl
```

离线输出应包含annotated MP4、segments CSV、timeline JSON、events JSONL和windows CSV。重点核对candidate低置信时立即为`unknown`、stable状态解释正确、动作开始/完成延迟、每小时误触发次数及事件去重。正式机器人请求默认关闭；只有连续测试片段F1@0.5≥0.75、背景召回≥0.90、事件Precision≥0.95并接入独立安全控制器后，才允许在本地工作流副本中启用。

## 9. 重要限制

- 不把MediaPipe单目`z`当作真实深度。
- YOLO可用于检测人、手、工具和零件，但不替代时序动作分类器。
- RGB与RGB提取的姿态称为双流；接入RGB-D后才称多模态。
- 不在测试集调整阈值、平滑或融合权重。
- VideoMAE V2是否优于MViT必须由自建验证集证明，并需核对上游权重许可。
- 不从不可信来源加载`.pt/.pth`文件；项目检查点和VideoMAE V2权重使用PyTorch安全权重加载模式，但仍应核对来源与SHA256。

更严格的开发约束和新对话复用说明见`AGENTS.md`。代码采用MIT许可，真实视频、数据和外部权重不包含在该许可中。
