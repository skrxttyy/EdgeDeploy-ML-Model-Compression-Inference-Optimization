# EdgeDeploy — ML Model Compression & Inference Optimization

A proposed experiment workflow for engineers selecting a smaller or faster model under a defined accuracy budget. It would compare quantization, pruning, knowledge distillation, and ONNX deployment against the same reference model on the intended inference hardware.

The main scenario is to choose a CPU inference candidate that meets a latency or memory constraint while preserving sufficient task quality.

**Status: Concept — implementation is not included in this repository.** No compression tools, exported models, inference benchmarks, or optimization gains are published.

## Proposed Workflow

1. Supply a reference model, preprocessing contract, calibration data, and a separate quality-evaluation set. Define the hardware, input shapes, batch sizes, and acceptable quality loss.
2. Establish a reference using the intended runtime and measurement boundary.
3. Create controlled candidates: quantized weights or activations where supported, a pruned model with any necessary fine-tuning, and a smaller student trained from the teacher.
4. Export compatible candidates to ONNX and compare their predictions with the corresponding source models before measuring runtime behavior.
5. Compare quality, serialized model size, memory use, latency distribution, and throughput. Select candidates that meet the stated constraints rather than optimizing a single metric in isolation.

## Proposed Design

A compact Python workflow would separate candidate generation, model export, and measurement. PyTorch and ONNX Runtime are proposed tools, not current dependencies.

Each experiment record would identify the model, transformation settings, runtime version, device, thread count, warmup procedure, timed repetitions, and input workload. Batch-one latency and batched throughput would be reported separately. Preprocessing and data transfer would have explicit inclusion rules.

Quantization, pruning, and distillation would initially be evaluated individually so their tradeoffs remain attributable. Combined transformations would be separate candidates. A sparse parameter tensor would not be assumed to improve latency without compatible execution kernels.

## Illustrative Example

For a classifier intended to process one request at a time, the proposed comparison would contain:

```text
candidate | task_quality | artifact_size | peak_memory
batch_size | latency_p50 | latency_p95 | throughput | hardware
```

This is a report schema, not a benchmark result or deployment recommendation.

## Scope & Limitations

The concept covers offline optimization of a supplied model. Export compatibility and integer-kernel support depend on operators and hardware. Smaller files need not imply lower latency, and a faster median need not satisfy tail-latency constraints. No universal compression ratio, speedup, or production deployment is claimed.
