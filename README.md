# EdgeDeploy

CPU MLP compression experiment: dynamic INT8 quantization, unstructured pruning and a distilled student.

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m edgedeploy
python -m unittest discover -s tests -v
```

`--data path.json` accepts the schema in `examples/input.json`.
`--output path.json` sets the report location (default: `results/report.json`).
Source: `edgedeploy/core.py`; checks: `tests/`; inputs: `examples/`.

Uses the bundled digits dataset. Timing is machine-specific. Pruned tensors still use dense kernels and storage. No ONNX export or peak-memory profiler is implemented. Training budget is fixed; test data never enters optimization.

The checked-in report is an executed demonstration, not a real-world benchmark.
Seed: 42 where randomness is used. Python 3.12.
