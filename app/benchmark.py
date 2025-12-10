import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from app.schemas import BenchmarkConfig, BenchmarkMetrics, OptimizationRequest


class BenchmarkRunner:
    def execute(
        self,
        artifact: Path,
        request: OptimizationRequest,
        samples: Optional[List[dict]],
    ) -> BenchmarkMetrics:
        metrics = BenchmarkMetrics()
        config = request.benchmark
        if not config or not config.enabled:
            metrics.metadata["status"] = "disabled"
            return metrics
        if artifact.suffix != ".onnx":
            metrics.metadata["status"] = "unsupported_format"
            return metrics
        try:
            import onnxruntime as ort
        except ImportError:
            metrics.metadata["status"] = "onnxruntime_missing"
            return metrics
        if not samples:
            metrics.metadata["status"] = "no_samples"
            return metrics
        session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
        feed = self._to_numpy(samples[0])
        warmup = config.warmup_steps
        for _ in range(warmup):
            session.run(None, feed)
        measure_steps = max(config.measurement_steps, 1)
        timings = []
        start_first = time.perf_counter()
        session.run(None, feed)
        end_first = time.perf_counter()
        timings.append(end_first - start_first)
        for _ in range(measure_steps - 1):
            sample_feed = self._to_numpy(samples[_ % len(samples)])
            start = time.perf_counter()
            session.run(None, sample_feed)
            end = time.perf_counter()
            timings.append(end - start)
        ttft = timings[0] * 1000
        p95 = np.percentile(np.array(timings) * 1000, 95)
        batch = config.batch_size or request.batch_size
        throughput = (batch * measure_steps) / sum(timings)
        metrics.ttft_ms = round(ttft, 4)
        metrics.p95_latency_ms = round(float(p95), 4)
        metrics.throughput_ips = round(float(throughput), 4)
        metrics.power_watts = None
        metrics.memory_usage_mb = None
        metrics.metadata["status"] = "ok"
        metrics.metadata["provider"] = "onnxruntime_cpu"
        return metrics

    def _to_numpy(self, sample: dict):
        result = {}
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.detach().cpu().numpy()
            else:
                result[key] = np.asarray(value)
        return result

