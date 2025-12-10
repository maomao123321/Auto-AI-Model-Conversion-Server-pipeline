from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, validator


class TargetFormat(str, Enum):
    onnx = "ONNX"
    tensorrt = "TENSORRT"
    coreml = "COREML"
    openvino = "OPENVINO"
    tflite = "TFLITE"
    qnn = "QNN"


class Quantization(str, Enum):
    fp32 = "FP32"
    fp16 = "FP16"
    int8 = "INT8"


class InputTensorSpec(BaseModel):
    name: str
    shape: List[int]
    dtype: str


class BenchmarkConfig(BaseModel):
    enabled: bool = False
    warmup_steps: int = 5
    measurement_steps: int = 20
    batch_size: Optional[int] = None

    @validator("warmup_steps", "measurement_steps", pre=True)
    def guard_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("steps must be non-negative")
        return value


class OptimizationRequest(BaseModel):
    model_id: str = Field(..., alias="model_id")
    target_format: TargetFormat
    quantization: Optional[Quantization] = Quantization.fp32
    batch_size: int = 1
    sequence_length: int = 16
    input_specs: Optional[List[InputTensorSpec]] = None
    target_device: Optional[str] = None
    target_precision: Optional[str] = None
    calibration_dataset_id: Optional[str] = None
    output_directory: Optional[str] = None
    benchmark: Optional[BenchmarkConfig] = None

    @validator("batch_size", "sequence_length", pre=True)
    def guard_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("value must be positive")
        return value


class BenchmarkMetrics(BaseModel):
    ttft_ms: Optional[float] = None
    p95_latency_ms: Optional[float] = None
    throughput_ips: Optional[float] = None
    power_watts: Optional[float] = None
    memory_usage_mb: Optional[float] = None
    metadata: Dict[str, str] = Field(default_factory=dict)


class OptimizationResponse(BaseModel):
    success: bool
    status_message: str
    output_path: Optional[str]
    original_size_mb: Optional[float]
    optimized_size_mb: Optional[float]
    theoretical_speedup: Optional[float]
    metrics: BenchmarkMetrics
    warnings: List[str] = Field(default_factory=list)
    diagnostics_path: Optional[str] = None

