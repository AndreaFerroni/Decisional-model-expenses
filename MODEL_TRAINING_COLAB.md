# Model Training & ONNX INT8 Export (Colab v1.0)

Training and ONNX INT8 export are orchestrated by [scripts/03_train_and_export.py](scripts/03_train_and_export.py) and wrapped for interactive GPU execution in [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb).

## Training Pipeline

1. **Prune-First Vocabulary Compression (30,000 tokens)**:
   - Before fine-tuning, the multilingual tokenizer is pruned to the top **30,000** banking-domain tokens (`~2.10 MB`), and the embedding table is resized accordingly so Transformer weights adapt directly to the pruned tokenization.
2. **Prototypical Bi-Encoder Fine-Tuning**:
   - Trained for 5 epochs with FP16 AMP on Colab **Tesla T4** (`batch_size=256`, `lr=3e-5`).
   - Supports both Cross-Entropy over scaled cosine similarities (`ce`) and CosFace (`cosface`).
   - **Champion**: `intfloat/multilingual-e5-small` (`ce`) -> **89.39% Micro Top-1** / **89.43% Macro-F1** on the 10k test set (`89.81%` FP32 -> `-0.42 pp` quantization delta).
3. **Validation-Driven ONNX INT8 Quantization**:
   - Exports a clean ONNX graph (`input_ids`, `attention_mask` -> L2-normalized `384D` sentence embeddings) and benchmarks `QUInt8_all`, `QInt8_all`, and `QInt8_matmul_gemm` on the validation set, selecting **`QUInt8_all` (32.10 MB)**.
4. **Phase 2 (`onnxruntime-web`) Compatibility**:
   - Standard `input_ids` / `attention_mask` INT64 inputs, self-contained `tokenizer.json`, and precomputed `taxonomy_embeddings.json` with calibrated Dual-Scope thresholds (`auto_threshold=0.35`, `suggest_threshold=0.45`, `suggest_margin=0.05`) are directly usable in browser WASM/WebGPU demos.

## Run Training

```bash
python scripts/03_train_and_export.py \
  --exp-name exp_c_e5_small \
  --model-name intfloat/multilingual-e5-small \
  --loss-type ce \
  --epochs 5 \
  --batch-size 256 \
  --lr 3e-5 \
  --prune-vocab 30000
```
