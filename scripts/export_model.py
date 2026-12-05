#!/usr/bin/env python3
"""
export_model.py
---------------
Exports a YOLOv8 PyTorch model to ONNX format, ready for use with the
yolov8_onnx_infer C++ node.

Usage
-----
  python3 scripts/export_model.py --model yolov8n.pt --imgsz 640
  python3 scripts/export_model.py --model yolov8n.pt --imgsz 640 --simplify

Requirements
------------
  pip install ultralytics onnx onnxsim

Output
------
  yolov8n.onnx   (dynamic batch, opset 12)
"""

import argparse
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Export YOLOv8 to ONNX")
    p.add_argument("--model",    default="yolov8n.pt",
                   help="YOLOv8 .pt weights (default: yolov8n.pt)")
    p.add_argument("--imgsz",   type=int, default=640,
                   help="Input image size (default: 640)")
    p.add_argument("--opset",   type=int, default=12,
                   help="ONNX opset version (default: 12)")
    p.add_argument("--simplify", action="store_true",
                   help="Run onnx-simplifier after export")
    p.add_argument("--half",    action="store_true",
                   help="Export FP16 model (requires CUDA)")
    return p.parse_args()


def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    args = parse_args()

    print(f"Loading model: {args.model}")
    model = YOLO(args.model)

    export_kwargs = dict(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=args.simplify,
        half=args.half,
        dynamic=False,   # static batch=1 for edge deployment
    )

    print(f"Exporting to ONNX (imgsz={args.imgsz}, opset={args.opset}, "
          f"simplify={args.simplify}, half={args.half}) ...")
    out_path = model.export(**export_kwargs)
    print(f"\nExported: {out_path}")
    print("\nVerifying with onnx.checker ...")

    try:
        import onnx
        m = onnx.load(str(out_path))
        onnx.checker.check_model(m)
        print("ONNX model check: OK")
        print(f"\nInput  : {[i.name for i in m.graph.input]}")
        print(f"Output : {[o.name for o in m.graph.output]}")
    except ImportError:
        print("onnx not installed; skipping model check. pip install onnx")
    except Exception as e:
        print(f"ONNX check failed: {e}")
        sys.exit(1)

    print(f"\nReady for C++ inference:")
    print(f"  ros2 launch yolov8_onnx_infer vision_node.launch.py \\")
    print(f"      model_path:=$(pwd)/{out_path}")


if __name__ == "__main__":
    main()
