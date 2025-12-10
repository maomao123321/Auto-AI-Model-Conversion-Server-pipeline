import shutil
import subprocess
from pathlib import Path

from app.errors import CalibrationDataError, DependencyMissingError
from app.pipelines.base import FormatPipeline, PipelineContext, PipelineResult
from app.schemas import Quantization


class TensorRTPipeline(FormatPipeline):
    name = "TENSORRT"

    def is_supported(self) -> bool:
        binary = shutil.which("trtexec")
        return binary is not None

    def run(self, context: PipelineContext) -> PipelineResult:
        if context.request.quantization == Quantization.int8 and not context.request.calibration_dataset_id:
            raise CalibrationDataError("TensorRT INT8 conversion requires calibration_dataset_id")
        binary = shutil.which("trtexec")
        if not binary:
            raise DependencyMissingError("TensorRT trtexec binary not found. Install NVIDIA TensorRT and ensure trtexec is on PATH.")
        engine_path = context.output_dir / "engine.plan"
        args = [
            binary,
            f"--onnx={context.onnx_path}",
            f"--saveEngine={engine_path}",
            "--explicitBatch",
        ]
        if context.request.quantization == Quantization.fp16:
            args.append("--fp16")
        if context.request.quantization == Quantization.int8:
            args.append("--int8")
        process = subprocess.run(args, capture_output=True, text=True)
        if process.returncode != 0:
            raise DependencyMissingError(f"TensorRT conversion failed: {process.stderr.strip()}")
        return PipelineResult(success=True, artifact_path=engine_path, message="tensorrt engine ready")

