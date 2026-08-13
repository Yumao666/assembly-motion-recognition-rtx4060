# 元数据示例

这三个 CSV 展示字段、匿名 ID、时间单位和动作标签的写法，不指向仓库中的真实视频。

正式使用时：

1. 将 `videos.csv` 中的路径替换为实际路径，并填写真实 SHA256。
2. `segments.csv` 的时间段不得重叠，标签必须来自 `configs/labels.yaml`。
3. 一名主体只能在 `splits.csv` 出现一次，且该主体的所有会话和视角使用同一个 split。
