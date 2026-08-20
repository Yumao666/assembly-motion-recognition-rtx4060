from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import load_config


def _config_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/base.yaml", help="YAML 配置文件")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="覆盖配置，可重复，例如 --set train.epochs=1",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assembly-motion",
        description="单人固定工位的人体装配动作识别工程",
    )
    parser.add_argument("--version", action="version", version=f"assembly-motion {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    collect = commands.add_parser("collect", help="USB 摄像头采集并登记会话元数据")
    _config_parser(collect)
    collect.add_argument("--camera", type=int, default=0)
    collect.add_argument("--subject-id", required=True)
    collect.add_argument("--session-id", required=True)
    collect.add_argument("--take-id", default="take01")
    collect.add_argument("--camera-id", default="cam01")
    collect.add_argument("--view", default="front45")
    collect.add_argument("--lighting", default="normal")
    collect.add_argument("--occlusion", default="none")
    collect.add_argument("--fps", type=int, default=None, help="覆盖配置中的目标帧率")
    collect.add_argument("--width", type=int, default=None, help="覆盖配置中的目标宽度")
    collect.add_argument("--height", type=int, default=None, help="覆盖配置中的目标高度")
    collect.add_argument("--backend", choices=["auto", "dshow", "msmf", "any"], default="auto")
    collect.add_argument("--fourcc", default="auto", help="auto、default、MJPG或YUY2")

    annotate = commands.add_parser("annotate", help="启动本地视频时间轴标注工具")
    _config_parser(annotate)
    annotate.add_argument("--video", required=True, help="要标注的视频文件")
    annotate.add_argument("--video-id", default=None, help="视频ID；默认使用文件名（不含扩展名）")
    annotate.add_argument("--output", default=None, help="片段CSV；默认使用配置中的segments_csv")
    annotate.add_argument("--host", default="127.0.0.1")
    annotate.add_argument("--port", type=int, default=8765)
    annotate.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")

    workzone = commands.add_parser("calibrate-workzone", help="一次配置固定工位操作区ROI")
    _config_parser(workzone)
    source = workzone.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", default=None, help="用于校准的代表性视频")
    source.add_argument("--camera", type=int, default=None, help="用于校准的摄像头编号")
    workzone.add_argument(
        "--time",
        type=float,
        default=None,
        metavar="SECONDS",
        help="视频代表帧时间（秒）；省略时打开可浏览的代表帧选择器",
    )
    workzone.add_argument("--output", required=True, help="输出本地ROI配置YAML")
    workzone.add_argument("--backend", choices=["auto", "dshow", "msmf", "any"], default="auto")
    workzone.add_argument("--fourcc", default="auto")
    workzone.add_argument("--width", type=int, default=None)
    workzone.add_argument("--height", type=int, default=None)
    workzone.add_argument("--fps", type=float, default=None)

    web = commands.add_parser("web", help="启动本地训练、标注、测试和实时识别工作台")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")

    validate = commands.add_parser("validate-data", help="校验视频、标注、类别和主体泄漏")
    _config_parser(validate)
    validate.add_argument("--verify-hashes", action="store_true")
    validate.add_argument("--skip-probe", action="store_true")
    validate.add_argument("--report", default="runs/data_validation.json")

    preprocess = commands.add_parser("preprocess", help="转恒帧率、生成训练索引并可选抽取姿态")
    _config_parser(preprocess)
    preprocess.add_argument("--no-transcode", action="store_true", help="仅建索引，不转码")
    preprocess.add_argument("--fps", type=int, default=None, help="覆盖配置中的目标帧率")
    preprocess.add_argument("--width", type=int, default=None, help="覆盖配置中的目标宽度")
    preprocess.add_argument("--height", type=int, default=None, help="覆盖配置中的目标高度")
    preprocess.add_argument("--pose", action="store_true")
    preprocess.add_argument("--decode-backend", choices=["auto", "torchcodec", "opencv"], default="auto")

    train = commands.add_parser("train", help="训练动作分类模型")
    _config_parser(train)
    train.add_argument("--run-name", default=None)

    evaluate = commands.add_parser("evaluate", help="在主体隔离划分上评估检查点")
    _config_parser(evaluate)
    evaluate.add_argument("--checkpoint", default=None)
    evaluate.add_argument("--split", choices=["train", "val", "test"], default="test")
    evaluate.add_argument("--output", default="runs/evaluation")
    evaluate.add_argument("--timeline-json", default=None)
    evaluate.add_argument("--video-id", default=None)
    evaluate.add_argument("--sample-fps", type=float, default=30.0)

    benchmark = commands.add_parser("benchmark", help="测量吞吐量、延迟和峰值显存")
    _config_parser(benchmark)
    benchmark.add_argument("--output", default="runs/benchmark.json")
    benchmark.add_argument("--inference-only", action="store_true")
    benchmark.add_argument("--warmup", type=int, default=10)
    benchmark.add_argument("--iterations", type=int, default=30)

    infer_video_parser = commands.add_parser("infer-video", help="识别完整视频并输出时间轴")
    _config_parser(infer_video_parser)
    infer_video_parser.add_argument("--checkpoint", required=True)
    infer_video_parser.add_argument("--input", required=True)
    infer_video_parser.add_argument("--output", default="runs/inference")
    infer_video_parser.add_argument("--save-windows", action="store_true")
    infer_video_parser.add_argument("--events-output", default=None, help="动作完成事件JSONL")

    infer_camera_parser = commands.add_parser("infer-camera", help="实时摄像头动作识别")
    _config_parser(infer_camera_parser)
    infer_camera_parser.add_argument("--checkpoint", required=True)
    infer_camera_parser.add_argument("--camera", type=int, default=0)
    infer_camera_parser.add_argument("--video-source", default=None, help="用录制视频模拟摄像头")
    infer_camera_parser.add_argument("--headless", action="store_true")
    infer_camera_parser.add_argument("--max-seconds", type=float, default=None)
    infer_camera_parser.add_argument("--events-output", default=None, help="动作完成事件JSONL")
    infer_camera_parser.add_argument("--backend", choices=["auto", "dshow", "msmf", "any"], default="auto")
    infer_camera_parser.add_argument("--fourcc", default="auto")
    infer_camera_parser.add_argument("--width", type=int, default=None)
    infer_camera_parser.add_argument("--height", type=int, default=None)
    infer_camera_parser.add_argument("--fps", type=float, default=None)

    robot_sim = commands.add_parser("robot-sim", help="消费动作事件并输出模拟机器人任务")
    robot_sim.add_argument("--events", required=True, help="动作完成事件JSONL")
    robot_sim.add_argument("--workflow", default="configs/hrc_workflow.yaml")
    robot_sim.add_argument("--output", default=None, help="模拟机器人任务JSONL；默认打印终端")

    coordinator = commands.add_parser("hrc-coordinator", help="确认门控的人机协作状态机")
    coordinator.add_argument("--actions", required=True, help="动作完成事件JSONL")
    coordinator.add_argument("--robot-status", default=None, help="机器人完成/失败状态JSONL")
    coordinator.add_argument("--workflow", default="configs/hrc_workflow.yaml")
    coordinator.add_argument("--output", required=True, help="机器人任务和工作流告警JSONL")
    coordinator.add_argument("--state", default="runs/hrc_state.json")
    coordinator.add_argument("--follow", action="store_true", help="持续跟随追加的JSONL")
    coordinator.add_argument("--poll-interval", type=float, default=0.25)

    export = commands.add_parser("export", help="导出轻量模型 ONNX")
    _config_parser(export)
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)

    package = commands.add_parser("package-weights", help="生成可公开发布的安全权重包")
    package.add_argument("--checkpoint", required=True)
    package.add_argument("--output", required=True)
    package.add_argument("--version", required=True)
    package.add_argument("--metrics", default=None)

    download = commands.add_parser("download-weights", help="下载并校验公开权重包")
    download.add_argument("--repo-id", required=True)
    download.add_argument("--revision", required=True)
    download.add_argument("--output", required=True)

    return parser


def _load(args) -> dict:
    return load_config(args.config, args.set)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = None
        labels_path = None
        if args.command not in {
            "web",
            "robot-sim",
            "hrc-coordinator",
            "package-weights",
            "download-weights",
        }:
            config = _load(args)
            labels_path = config["data"]["labels"]
        if args.command == "collect":
            from .data.collect import collect_camera

            paths = collect_camera(
                output_dir=Path(config["data"]["root"]) / "raw" / args.session_id,
                videos_csv=config["data"]["videos_csv"],
                camera_index=args.camera,
                subject_id=args.subject_id,
                session_id=args.session_id,
                take_id=args.take_id,
                camera_id=args.camera_id,
                view=args.view,
                lighting=args.lighting,
                occlusion=args.occlusion,
                fps=args.fps or int(config["data"].get("target_fps", 30)),
                width=args.width or int(config["data"].get("target_width", 1920)),
                height=args.height or int(config["data"].get("target_height", 1080)),
                backend=args.backend,
                fourcc=args.fourcc,
            )
            print(json.dumps({"recorded": [str(path) for path in paths]}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "annotate":
            from .annotation.server import run_annotation_server

            segments_path = args.output or config["data"]["segments_csv"]
            run_annotation_server(
                video_path=args.video,
                video_id=args.video_id or Path(args.video).stem,
                labels_path=labels_path,
                segments_path=segments_path,
                host=args.host,
                port=args.port,
                open_browser=not args.no_browser,
            )
            return 0

        if args.command == "calibrate-workzone":
            from .data.workzone import calibrate_workzone

            roi = calibrate_workzone(
                args.config,
                args.output,
                video_path=args.video,
                camera_index=args.camera,
                frame_time_s=args.time,
                camera_backend=args.backend,
                camera_fourcc=args.fourcc,
                camera_width=args.width or int(config["data"].get("target_width", 1920)),
                camera_height=args.height or int(config["data"].get("target_height", 1080)),
                camera_fps=args.fps or float(config["data"].get("target_fps", 30)),
            )
            print(
                json.dumps(
                    {"output": str(Path(args.output).resolve()), "workzone_roi": roi},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command == "web":
            from .web.app import run_web

            run_web(args.host, args.port, open_browser=not args.no_browser)
            return 0

        if args.command == "validate-data":
            from .data.validate import save_validation_report, validate_dataset

            report = validate_dataset(
                config["data"]["videos_csv"],
                config["data"]["segments_csv"],
                config["data"]["splits_csv"],
                labels_path,
                config["data"]["root"],
                verify_hashes=args.verify_hashes,
                probe_videos=not args.skip_probe,
                window_s=float(config["data"].get("window_s", 2.0)),
                background_guard_s=float(
                    config.get("background_sampling", {}).get("guard_s", 0.25)
                ),
                background_stride_s=float(
                    config.get("background_sampling", {}).get("stride_s", 1.0)
                ),
            )
            save_validation_report(report, args.report)
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
            return 0 if report.ok else 2

        if args.command == "preprocess":
            from .data.preprocess import build_clip_index

            rows = build_clip_index(
                config["data"]["videos_csv"],
                config["data"]["segments_csv"],
                config["data"]["splits_csv"],
                labels_path,
                config["data"]["clips_csv"],
                config["data"]["root"],
                background_candidates_csv=config["data"].get(
                    "background_candidates_csv"
                ),
                transcode=not args.no_transcode,
                fps=args.fps or int(config["data"].get("target_fps", 30)),
                width=args.width or int(config["data"].get("target_width", 1920)),
                height=args.height or int(config["data"].get("target_height", 1080)),
                window_s=float(config["data"].get("window_s", 2.0)),
                background_enabled=bool(
                    config.get("background_sampling", {}).get("enabled", True)
                ),
                background_guard_s=float(
                    config.get("background_sampling", {}).get("guard_s", 0.25)
                ),
                background_stride_s=float(
                    config.get("background_sampling", {}).get("stride_s", 1.0)
                ),
                background_target_per_class_ratio=float(
                    config.get("background_sampling", {}).get("target_per_class_ratio", 2.0)
                ),
                background_selection=str(
                    config.get("background_sampling", {}).get("selection", "stratified")
                ),
                seed=int(config["project"].get("seed", 2026)),
            )
            result = {
                "clips": len(rows),
                "clips_csv": config["data"]["clips_csv"],
                "background_candidates_csv": config["data"].get(
                    "background_candidates_csv"
                ),
            }
            if args.pose:
                from .data.pose import build_pose_cache

                result["pose_created"] = build_pose_cache(
                    config["data"]["clips_csv"],
                    config["data"]["pose_cache_dir"],
                    num_frames=int(config["model"]["num_frames"]),
                    window_s=float(config["data"].get("window_s", 2.0)),
                    backend=args.decode_backend,
                )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "train":
            from .training import train_project

            output = train_project(config, labels_path, args.run_name)
            print(f"训练完成：{output}")
            return 0

        if args.command == "evaluate":
            from .evaluation import evaluate_checkpoint, evaluate_timeline

            if args.timeline_json:
                if not args.video_id:
                    raise ValueError("连续视频评估需要同时提供 --video-id")
                metrics = evaluate_timeline(
                    labels_path,
                    config["data"]["segments_csv"],
                    args.video_id,
                    args.timeline_json,
                    args.output,
                    args.sample_fps,
                )
            else:
                if not args.checkpoint:
                    raise ValueError("分类评估需要 --checkpoint")
                metrics = evaluate_checkpoint(
                    config, labels_path, args.checkpoint, args.split, args.output
                )
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
            return 0

        if args.command == "benchmark":
            from .benchmark import benchmark_model
            from .labels import LabelMap

            result = benchmark_model(
                config,
                len(LabelMap.from_file(labels_path)),
                args.output,
                backward=not args.inference_only,
                warmup=args.warmup,
                iterations=args.iterations,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "infer-video":
            from .inference.video import infer_video

            result = infer_video(
                config,
                labels_path,
                args.checkpoint,
                args.input,
                args.output,
                save_windows=args.save_windows,
                events_output=args.events_output,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "infer-camera":
            from .inference.camera import infer_camera

            result = infer_camera(
                config,
                labels_path,
                args.checkpoint,
                camera_index=args.camera,
                video_source=args.video_source,
                headless=args.headless,
                max_seconds=args.max_seconds,
                events_output=args.events_output,
                camera_backend=args.backend,
                camera_fourcc=args.fourcc,
                camera_width=args.width or int(config["data"].get("target_width", 1920)),
                camera_height=args.height or int(config["data"].get("target_height", 1080)),
                camera_fps=args.fps or float(config["data"].get("target_fps", 30)),
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "robot-sim":
            from .hrc import simulate_robot

            result = simulate_robot(args.events, args.workflow, args.output)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "hrc-coordinator":
            from .hrc import coordinate_hrc

            result = coordinate_hrc(
                args.actions,
                args.workflow,
                args.output,
                robot_status_path=args.robot_status,
                state_path=args.state,
                follow=args.follow,
                poll_interval_s=args.poll_interval,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "export":
            from .export import export_onnx
            from .labels import LabelMap

            output = export_onnx(config, len(LabelMap.from_file(labels_path)), args.checkpoint, args.output)
            print(f"已导出：{output}")
            return 0

        if args.command == "package-weights":
            from .weights import package_weights

            result = package_weights(
                args.checkpoint, args.output, args.version, metrics_path=args.metrics
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "download-weights":
            from .weights import download_weights

            result = download_weights(args.repo_id, args.revision, args.output)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
    except KeyboardInterrupt:
        print("用户中断", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI converts operational errors to a clean exit code
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
