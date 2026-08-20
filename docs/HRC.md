# 连续人机协作事件协议

实时界面同时提供候选与稳定结果。候选用于快速观察；稳定结果经过EMA和持续时间确认，只有稳定动作结束才产生`action_completed`。

低于阈值输出`unknown`。`background`是模型明确识别出的训练类别，不是低置信度兜底。短缺口期间稳定栏可能保留旧动作，并显示`bridging_short_gap`。

## 工作流

默认顺序定义在`configs/hrc_workflow.yaml`：

`pick_part → align_and_join_part → tighten_fasteners(机器人确认) → route_flexible_part → place_part → confirm_ready → transfer_workpiece(机器人确认)`

仓库默认`robot_requests_enabled: false`。只有连续测试达到项目门槛、外部安全控制器就绪后，才在本地工作流副本中改为`true`。`robot-sim`仅在模拟进程内临时启用，不修改配置。

```powershell
assembly-motion hrc-coordinator `
  --actions runs\live_events.jsonl `
  --robot-status runs\robot_status.jsonl `
  --workflow configs\hrc_workflow.yaml `
  --output runs\robot_requests.jsonl `
  --state runs\hrc_state.json --follow
```

机器人完成消息示例：

```json
{"schema_version":1,"event_type":"robot_task_completed","task_id":"REQUEST_TASK_ID","status":"simulated"}
```

失败使用`robot_task_failed`。任务未确认时出现的新人体动作只产生`action_while_robot_busy`警告，不推进流程。重复`event_id`不会重复请求任务。

```powershell
assembly-motion robot-sim --events runs\VIDEO_events.jsonl `
  --workflow configs\hrc_workflow.yaml --output runs\robot_sim.jsonl
```

以上接口只生成模拟JSON，不连接真实机器人。真实部署必须增加安全PLC/控制器、互锁、工作区检测和急停。
