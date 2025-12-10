## Auto Optimization Service Pipeline

The service provides a REST endpoint that accepts a Hugging Face `model_id` and produces deployment-ready artifacts (ONNX, TensorRT, CoreML, OpenVINO, TFLite, Qualcomm QNN). It auto-detects processors, builds dummy inputs, exports ONNX, fans out to format-specific pipelines, and reports optimization plus benchmarking metrics (TTFT, P95 latency, throughput, power, memory usage). Benchmarking currently runs on CPU via ONNX Runtime and returns placeholders for unsupported formats.

### Environment Setup with uv

1. Install `uv` (see https://github.com/astral-sh/uv for platform-specific instructions).
2. Ensure a Python 3.11 runtime is available (TensorFlow and addons do not yet support 3.12):
   ```
   uv python install 3.11
   ```
3. Create and activate an isolated environment pinned to 3.11:
   ```
   uv venv --python 3.11
   source .venv/bin/activate
   ```
   On Windows, use `.venv\Scripts\activate`.
4. Install project dependencies from `pyproject.toml`:
   ```
   uv sync
   ```
   This step also installs testing tools such as `pytest`.

### Running the API

Start the server inside the activated environment:
```
uv run uvicorn app.main:app --reload
```

Send a request to verify the pipeline:
```bash
curl -X POST http://127.0.0.1:8000/v1/optimize \
  -H "Content-Type: application/json" \
  -d '{
        "model_id": "bert-base-uncased",
        "target_format": "ONNX",
        "quantization": "FP16",
        "benchmark": {"enabled": true, "warmup_steps": 2, "measurement_steps": 5}
      }'
```

Artifacts appear under `/tmp/mcp_outputs/<model>/<format>`. For INT8 conversions, supply `calibration_dataset_id`. TensorRT, OpenVINO, CoreML, and QNN pipelines require their vendor toolchains to be pre-installed and available in the environment.

### Running Tests

Execute the targeted test suite with:
```
uv run pytest tests/test_utils.py
```

### Notes

- `uv sync` respects the locked dependency versions declared in `pyproject.toml`.
- Use `uv run <command>` for any CLI that needs the project environment (e.g., benchmarking scripts).
- When working with GPU-specific pipelines, ensure the environment variables and drivers mentioned in the blog specification are configured before launching the service.

