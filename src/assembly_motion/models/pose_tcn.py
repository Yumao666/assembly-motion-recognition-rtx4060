from __future__ import annotations


def build_pose_tcn(num_classes: int, landmarks: int = 75, features: int = 5, dropout: float = 0.2):
    from torch import nn

    class ResidualTemporalBlock(nn.Module):
        def __init__(self, channels: int, dilation: int) -> None:
            super().__init__()
            padding = dilation
            self.net = nn.Sequential(
                nn.Conv1d(channels, channels, 3, padding=padding, dilation=dilation),
                nn.BatchNorm1d(channels),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Conv1d(channels, channels, 3, padding=padding, dilation=dilation),
                nn.BatchNorm1d(channels),
            )
            self.activation = nn.ReLU(inplace=True)

        def forward(self, inputs):
            return self.activation(inputs + self.net(inputs))

    class PoseTCN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            channels = 192
            self.input_projection = nn.Sequential(
                nn.Conv1d(landmarks * features, channels, 1),
                nn.BatchNorm1d(channels),
                nn.ReLU(inplace=True),
            )
            self.backbone = nn.Sequential(
                ResidualTemporalBlock(channels, 1),
                ResidualTemporalBlock(channels, 2),
                ResidualTemporalBlock(channels, 4),
                ResidualTemporalBlock(channels, 8),
            )
            self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels, num_classes))

        def forward(self, inputs):
            if inputs.ndim != 4:
                raise ValueError("PoseTCN 输入必须为 [B,T,J,F]")
            batch, time, joints, feature_count = inputs.shape
            if joints != landmarks or feature_count != features:
                raise ValueError(
                    f"PoseTCN 期望 J={landmarks}, F={features}，收到 J={joints}, F={feature_count}"
                )
            inputs = inputs.reshape(batch, time, joints * feature_count).transpose(1, 2)
            return self.head(self.backbone(self.input_projection(inputs)))

    return PoseTCN()
