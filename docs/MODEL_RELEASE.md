# 权重打包、上传与下载

## 1. 生成公开模型包

不要直接公开训练用`best.pt`，其中可能包含优化器状态和本地配置。

```powershell
assembly-motion package-weights `
  --checkpoint runs\formal_mvit\formal_mvit_seed42\best.pt `
  --metrics runs\formal_mvit\formal_mvit_seed42\test\test_metrics.json `
  --version v1.0.0 --output dist_weights\mvit_v2_s_workzone_v1.0.0
```

输出包含`model.safetensors`、推理配置、标签、模型卡、指标和SHA256，并移除优化器、本地绝对数据路径和训练数据路径。

## 2. 上传Hugging Face

```powershell
hf auth login
hf upload YOUR_ACCOUNT/assembly-motion-mvit-v2-s-workzone `
  dist_weights\mvit_v2_s_workzone_v1.0.0 . --repo-type model
```

上传前复核模型卡、数据授权、主体知情同意、上游权重许可和测试指标。不要上传真实视频、身份映射或训练日志中的本地路径。随后在GitHub创建同版本Release，上传相同模型包或提供Hugging Face固定revision链接及SHA256。

## 3. 用户下载验证

```powershell
assembly-motion download-weights `
  --repo-id YOUR_ACCOUNT/assembly-motion-mvit-v2-s-workzone `
  --revision v1.0.0 --output weights\mvit_v2_s_workzone_v1.0.0

assembly-motion infer-video `
  --config weights\mvit_v2_s_workzone_v1.0.0\config.yaml `
  --checkpoint weights\mvit_v2_s_workzone_v1.0.0\model.safetensors `
  --input VIDEO.mp4 --output runs\published_weight_test
```

下载命令会根据`manifest.json`校验每个文件。配置、ROI、标签版本不匹配时推理会拒绝加载。
