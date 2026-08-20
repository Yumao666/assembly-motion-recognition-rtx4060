# 正式数据集与训练流程

本流程面向单人、固定工位、单路RGB的版本3六类协议。正式模型训练前不得改变`configs/labels.yaml`中的动作边界。

## 1. 数据规模与划分

- 12名匿名主体：8人train、2人val、2人test，采集前固定划分。
- 每人20个完整循环，共至少1200个有效动作片段。
- 每人2个会话；每会话2段视频；每段5个循环。
- 每段开头、结尾各保留5秒背景；对齐装合后和最终确认后保留3–5秒模拟机器人阶段。
- 每个会话另录约2分钟困难背景，包括伸手未取件、寻找零件、动作中止、手停在操作区和机器人单独运动。
- 同一主体的全部视频只能属于一个split。文件名和CSV只能使用`S001`等匿名ID。

## 2. 相机验收与ROI

正式原始视频要求1920×1080、恒定30 fps。相机固定在工位前方偏转35–45°，距离1.2–1.8 m、高1.4–1.7 m、俯角20–35°。锁定曝光、白平衡和焦距，建议快门1/100–1/250秒、照度500–1000 lux。

```powershell
python scripts\probe_cameras.py --max-index 5 --backend auto --fourcc MJPG `
  --width 1920 --height 1080 --fps 30

assembly-motion calibrate-workzone `
  --config configs\formal_mc3_18_workzone.yaml --camera 0 `
  --backend auto --fourcc MJPG --width 1920 --height 1080 --fps 30 `
  --output configs\station_mc3.local.yaml

assembly-motion calibrate-workzone `
  --config configs\formal_mvit_v2_s_workzone.yaml --camera 0 `
  --backend auto --fourcc MJPG --width 1920 --height 1080 --fps 30 `
  --output configs\station_mvit.local.yaml
```

两次校准必须使用同一固定相机、同一取景和相同矩形范围；完成后比较两个本地配置的`input.workzone_roi`，确保一致。之所以保留两个文件，是因为它们分别继承MC3和MViT模型配置。相机位置、分辨率、变焦或裁切变化后必须重新校准。不同摄像头不得直接共用手机试拍ROI。仓库内工作区配置自带的ROI只是示例值，不能代替上述校准。

## 3. 采集与标注

```powershell
assembly-motion collect --config configs\station_mc3.local.yaml `
  --camera 0 --backend auto --fourcc MJPG `
  --subject-id S001 --session-id S001_A --take-id take01 --view front45

assembly-motion annotate --config configs\station_mc3.local.yaml `
  --video data\raw\S001_A\VIDEO.mp4 --video-id VIDEO
```

只标有意义动作。未标注空隙由预处理生成背景；普通动作间隔要生成安全2秒背景，间隔至少需要`2秒窗口+两侧各0.25秒保护区=2.5秒`。

## 4. 校验与预处理

```powershell
assembly-motion validate-data --config configs\station_mc3.local.yaml `
  --verify-hashes --report runs\formal_validation.json

assembly-motion preprocess --config configs\station_mc3.local.yaml
```

`clips.csv`是最终训练索引，不是全部空隙列表。`background_candidates.csv`保存每个安全候选、视频、空隙类型、是否选中和未选原因。正式默认背景目标为单个动作类别中位数的2倍，并在视频和空隙间分层选择。

## 5. MC3消融与MViT正式训练

先用MC3比较全画面和ROI，并只在验证集比较背景比例1、2、3：

```powershell
assembly-motion train --config configs\station_mc3.local.yaml `
  --run-name formal_mc3_roi_seed42

assembly-motion train --config configs\station_mc3.local.yaml `
  --set input.crop_mode=full --set input.workzone_roi=[0.0,0.0,1.0,1.0] `
  --run-name formal_mc3_full_seed42

assembly-motion train --config configs\station_mc3.local.yaml `
  --set background_sampling.target_per_class_ratio=1.0 `
  --run-name formal_mc3_bg1_seed42
```

确认ROI、背景和连续后处理后训练MViT：

```powershell
assembly-motion train --config configs\station_mvit.local.yaml `
  --run-name formal_mvit_seed42
```

MC3使用batch 8；MViT使用batch 2、梯度累积4。两者均为50轮、冻结主干5轮、AdamW、主干LR `1e-4`、分类头LR `1e-3`、权重衰减`0.05`、warmup 5轮、标签平滑`0.1`、早停10轮。

验证集每类不足20条时程序跳过温度拟合并使用`temperature=1.0`。没有专门OOD验证集时不自动调unknown阈值。

## 6. 评估与发布门槛

```powershell
assembly-motion evaluate --config configs\station_mvit.local.yaml `
  --checkpoint runs\formal_mvit\formal_mvit_seed42\best.pt --split test `
  --output runs\formal_mvit\formal_mvit_seed42\test

assembly-motion benchmark --config configs\station_mvit.local.yaml `
  --set model.pretrained=false --set train.batch_size=1 `
  --output runs\formal_mvit\formal_mvit_seed42\benchmark.json
```

固定配置后用3个随机种子报告均值和标准差。建议机器人联调门槛：连续片段F1@0.5≥0.75、背景召回≥0.90、机器人触发事件Precision≥0.95，并报告P95完成延迟和每小时误触发数。未达到时机器人请求保持禁用。
