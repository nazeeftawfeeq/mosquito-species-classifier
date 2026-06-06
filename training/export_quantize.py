"""
Export and quantize the KD Stage 2 MobileNetV3-Small student.

Steps:
  1. Load FP32 model from CKPT_KD_FINAL
  2. Export to ONNX (FP32)
  3. Apply dynamic INT8 quantization (Linear layers)
  4. Save quantized model and report size comparison

Run after train_kd_stage2.py has produced kd_student_mobilenetv3.pth.

Run:
    python training/export_quantize.py
"""

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import timm
import onnxruntime as ort
from torch.utils.data import DataLoader

from config import (
    CKPT_KD_FINAL, CKPT_KD_QUANT, CKPT_ONNX,
    CLASSES, NUM_WORKERS, PIN_MEMORY, SEED,
)
from data.splits import make_splits
from data.dataset import MosquitoDataset
from data.transforms import val_transforms
from training.engine import full_evaluate


def benchmark_onnx(onnx_path: Path, loader, n_batches=20):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    times = []
    for i, (images, _) in enumerate(loader):
        if i >= n_batches:
            break
        arr = images.numpy()
        t0 = time.perf_counter()
        sess.run(None, {in_name: arr})
        times.append(time.perf_counter() - t0)
    return (sum(times) / len(times)) * 1000


def benchmark_inference(model, loader, device, n_batches=20):
    model.eval()
    model.to(device)
    times = []
    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            if i >= n_batches:
                break
            images = images.to(device)
            t0 = time.perf_counter()
            _ = model(images)
            times.append(time.perf_counter() - t0)
    avg_ms = (sum(times) / len(times)) * 1000
    return avg_ms


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / 1e6


def run():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load FP32 model ───────────────────────────────────────────────────────
    model_fp32 = timm.create_model("mobilenetv3_small_100", pretrained=False,
                                   num_classes=len(CLASSES))
    model_fp32.load_state_dict(torch.load(CKPT_KD_FINAL, map_location="cpu"))
    model_fp32.eval()
    print(f"FP32 model loaded from {CKPT_KD_FINAL.name}")

    # ── Data (for accuracy verification after quantization) ───────────────────
    df      = make_splits()
    test_ds = MosquitoDataset("test", df, image_size=224, transform=val_transforms)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    # ── ONNX export ───────────────────────────────────────────────────────────
    print("\n── Exporting to ONNX ────────────────────────────────────────────")
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model_fp32, dummy, str(CKPT_ONNX),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=18,
        do_constant_folding=True,
    )
    print(f"  ONNX saved: {CKPT_ONNX}  ({file_size_mb(CKPT_ONNX):.1f} MB)")

    # ── Dynamic INT8 quantization ─────────────────────────────────────────────
    print("\n── Applying dynamic INT8 quantization ───────────────────────────")
    model_int8 = torch.quantization.quantize_dynamic(
        model_fp32, {nn.Linear}, dtype=torch.qint8
    )
    torch.save(model_int8, CKPT_KD_QUANT)
    print(f"  INT8 model saved: {CKPT_KD_QUANT}  ({file_size_mb(CKPT_KD_QUANT):.1f} MB)")

    # ── Size comparison ───────────────────────────────────────────────────────
    fp32_mb = file_size_mb(CKPT_KD_FINAL)
    int8_mb = file_size_mb(CKPT_KD_QUANT)
    onnx_mb = file_size_mb(CKPT_ONNX)

    print("\n── Model size comparison ────────────────────────────────────────")
    print(f"  FP32 .pth  : {fp32_mb:.1f} MB")
    print(f"  INT8 .pth  : {int8_mb:.1f} MB  ({(1 - int8_mb/fp32_mb)*100:.0f}% smaller)")
    print(f"  ONNX FP32  : {onnx_mb:.1f} MB")

    # ── Inference benchmark (CPU) ─────────────────────────────────────────────
    cpu = torch.device("cpu")
    print("\n── Inference benchmark (CPU, batch=64) ─────────────────────────")
    fp32_ms  = benchmark_inference(model_fp32, test_loader, cpu)
    int8_ms  = benchmark_inference(model_int8, test_loader, cpu)
    onnx_ms  = benchmark_onnx(CKPT_ONNX, test_loader)
    print(f"  FP32 avg batch time : {fp32_ms:.1f} ms")
    print(f"  INT8 avg batch time : {int8_ms:.1f} ms  ({fp32_ms/int8_ms:.2f}× speedup)")
    print(f"  ONNX avg batch time : {onnx_ms:.1f} ms  ({fp32_ms/onnx_ms:.2f}× speedup vs FP32)")

    # ── Accuracy check on quantized model ────────────────────────────────────
    print("\n── Quantized model accuracy (test set) ─────────────────────────")
    metrics, cm = full_evaluate(
        model_int8, test_loader, cpu, CLASSES, test_df,
        avg_epoch_time_s=0.0, total_train_time_s=0.0,
        best_epoch=0, best_val_acc=0.0,
        exp_name="kd_mobilenet_int8",
    )
    print(f"\n  Test acc : {metrics['accuracy']:.4f}")
    print(f"  Macro F1 : {metrics['f1_macro']:.4f}")
    print(f"  Anoph. R : {metrics['per_class_recall'].get('anopheles', 0):.4f}")


if __name__ == "__main__":
    run()
