# 数据目录

- `raw/`：采集原始视频，只读保存，不在预处理时覆盖。
- `metadata/`：`videos.csv`、`segments.csv`、`splits.csv`。
- `processed/videos/`：1080p恒定30fps派生视频。
- `processed/clips.csv`：训练片段索引，`sample_source`区分人工动作与自动背景。
- `processed/poses/`：可选姿态缓存。
- `synthetic/`：测试脚本生成的非真人合成数据。

真实数据、训练权重和推理输出默认不提交版本控制。
