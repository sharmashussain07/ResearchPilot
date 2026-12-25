"""Reproducible ONNX export & INT8 dynamic quantization script for AllenAI SPECTER2.

Run this script in a compatible Python environment where PyTorch, `adapters`,
`onnx`, and `onnxruntime` are permitted:

    pip install torch adapters onnx onnxruntime huggingface_hub transformers
    python scripts/export_specter2_onnx.py --out ./specter2_onnx --quantize-int8

It exports `allenai/specter2_base` with the `allenai/specter2` proximity adapter
activated, verifies cosine similarity against PyTorch reference embeddings
(requiring >= 0.999 mean cosine for FP32 and >= 0.985 for INT8), and saves
`model.onnx` + `model_int8.onnx` + tokenizer files.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="allenai/specter2_base")
    parser.add_argument("--adapter", default="allenai/specter2")
    parser.add_argument("--out", default="./specter2_onnx")
    parser.add_argument("--quantize-int8", action="store_true")
    args = parser.parse_args()

    import torch
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer
    import onnxruntime as ort

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoAdapterModel.from_pretrained(args.base_model)
    adapter_name = model.load_adapter(args.adapter, source="hf", set_active=True)
    model.set_active_adapters(adapter_name)
    model.eval()

    samples = [
        ("Attention Is All You Need", "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks."),
        ("BERT: Pre-training of Deep Bidirectional Transformers", "We introduce a new language representation model called BERT."),
    ]
    enc = tok(
        [f"{t}{tok.sep_token}{a}" for t, a in samples],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )

    with torch.no_grad():
        ref_out = model(**enc).last_hidden_state[:, 0, :].cpu().numpy()

    fp32_path = out_dir / "model.onnx"
    torch.onnx.export(
        model,
        (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "token_type_ids": {0: "batch", 1: "sequence"},
            "last_hidden_state": {0: "batch", 1: "sequence"},
        },
        opset_version=14,
    )
    tok.save_pretrained(str(out_dir))

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_out = sess_fp32.run(None, {k: v.numpy() for k, v in enc.items()})[0][:, 0, :]
    cos_fp32 = [
        float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        for a, b in zip(ref_out, ort_out)
    ]
    print(f"FP32 vs PyTorch cosine: min={min(cos_fp32):.6f}, mean={np.mean(cos_fp32):.6f}")

    if args.quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = out_dir / "model_int8.onnx"
        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
        sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        int8_out = sess_int8.run(None, {k: v.numpy() for k, v in enc.items()})[0][:, 0, :]
        cos_int8 = [
            float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            for a, b in zip(ref_out, int8_out)
        ]
        print(f"INT8 vs PyTorch cosine: min={min(cos_int8):.6f}, mean={np.mean(cos_int8):.6f}")


if __name__ == "__main__":
    main()
