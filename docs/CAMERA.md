# Windows摄像头使用与排查

## 探测结果怎么看

`status=accepted`表示设备接受了请求格式；`status=fallback`表示摄像头能用，但实际分辨率或帧率与请求不同；`not_found`表示该索引没有可读取设备。

此前`USB2.0 HD UVC WebCam`已经在index 0成功读取1280×720@约30 fps。后续警告来自扫描不存在的1–8号索引，不是index 0失败。该设备可做实时功能测试，但不能作为正式1080p采集相机。

```powershell
python scripts\probe_cameras.py --max-index 5 --stop-after-misses 3 `
  --backend auto --fourcc MJPG --width 1920 --height 1080 --fps 30
```

程序在Windows依次尝试DirectShow、MSMF和自动后端，并尝试MJPG、YUY2和设备默认格式。正式`collect`要求实际格式完全匹配；`infer-camera`允许fallback。

## 720p摄像头功能测试

先为它单独校准ROI：

```powershell
assembly-motion calibrate-workzone --config configs\mc3_18_workzone.yaml `
  --camera 0 --backend auto --fourcc MJPG --width 1280 --height 720 --fps 30 `
  --output configs\internal_camera.local.yaml

assembly-motion infer-camera --config configs\internal_camera.local.yaml `
  --checkpoint runs\YOUR_RUN\best.pt --camera 0 `
  --backend auto --fourcc MJPG --width 1280 --height 720 --fps 30
```

模型若由手机或另一台相机训练，即使程序能运行也可能因视角和成像差异导致精度下降。

## 故障排查顺序

1. 关闭Windows相机、Teams、OBS和占用摄像头的浏览器页面。
2. 在“设置→隐私和安全性→相机”中允许桌面应用访问。
3. 在设备管理器确认设备正常，重新插拔USB 3端口。
4. 分别尝试`--backend dshow`和`--backend msmf`。
5. 分别尝试`--fourcc MJPG`、`YUY2`和`default`。
6. 先用设备实际支持的720p测试，再检查是否确实支持1080p30。
7. 新摄像头、更换端口导致index变化时重新探测；移动、变焦或改分辨率后重新校准ROI。

## 选型

- 正式优先：支持标准UVC的e-con Systems See3CAM_24CUG，Full HD彩色全局快门、USB 3.1。
- 预算方案：Logitech Brio 4K，使用1080p30并锁定曝光、白平衡和焦距。
- 非UVC工业相机通常需要厂商SDK，不能保证能通过OpenCV索引直接打开，采购前必须确认UVC/DirectShow支持。
