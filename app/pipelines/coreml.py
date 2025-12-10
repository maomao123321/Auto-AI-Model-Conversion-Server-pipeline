from pathlib import Path

from app.errors import CalibrationDataError, DependencyMissingError
from app.pipelines.base import FormatPipeline, PipelineContext, PipelineResult
from app.schemas import Quantization


class CoreMLPipeline(FormatPipeline):
    name = "COREML"

    def is_supported(self) -> bool:
        try:
            import coremltools as ct
        except ImportError:
            return False
        return hasattr(ct, "converters")

    def run(self, context: PipelineContext) -> PipelineResult:
        try:
            import coremltools as ct
        except ImportError as exc:
            raise DependencyMissingError("coremltools is not installed") from exc
        if context.request.quantization == Quantization.int8:
            raise CalibrationDataError("CoreML INT8 requires custom tooling not available in this pipeline")
        precision = None
        if context.request.quantization == Quantization.fp16:
            precision = ct.precision.FLOAT16
        model = ct.converters.onnx.convert(model=str(context.onnx_path), convert_to="mlprogram", compute_precision=precision)
        output_path = context.output_dir / "model.mlpackage"
        model.save(str(output_path))
        return PipelineResult(success=True, artifact_path=output_path, message="coreml bundle ready")

