import os
import subprocess
from pathlib import Path

from app.errors import CalibrationDataError, DependencyMissingError
from app.pipelines.base import FormatPipeline, PipelineContext, PipelineResult
from app.schemas import Quantization


class QNNPipeline(FormatPipeline):
    name = "QNN"

    def is_supported(self) -> bool:
        sdk_root = os.environ.get("QNN_SDK_ROOT")
        if not sdk_root:
            return False
        converter = Path(sdk_root) / "bin" / "x86_64-linux-clang" / "qnn-onnx-converter"
        return converter.exists()

    def run(self, context: PipelineContext) -> PipelineResult:
        sdk_root = os.environ.get("QNN_SDK_ROOT")
        if not sdk_root:
            raise DependencyMissingError("QNN_SDK_ROOT is not defined")
        converter = Path(sdk_root) / "bin" / "x86_64-linux-clang" / "qnn-onnx-converter"
        if not converter.exists():
            raise DependencyMissingError("qnn-onnx-converter not found under QNN_SDK_ROOT")
        if context.request.quantization == Quantization.int8 and not context.request.calibration_dataset_id:
            raise CalibrationDataError("QNN INT8 requires calibration_dataset_id")
        output_file = context.output_dir / "qnn_package"
        args = [
            str(converter),
            "--input_network",
            str(context.onnx_path),
            "--output_dir",
            str(context.output_dir),
            "--output_package",
            str(output_file),
        ]
        process = subprocess.run(args, capture_output=True, text=True)
        if process.returncode != 0:
            raise DependencyMissingError(f"QNN conversion failed: {process.stderr.strip()}")
        return PipelineResult(success=True, artifact_path=output_file, message="qnn package ready")

