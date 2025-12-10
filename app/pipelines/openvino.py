from pathlib import Path

from app.errors import CalibrationDataError, DependencyMissingError
from app.pipelines.base import FormatPipeline, PipelineContext, PipelineResult
from app.schemas import Quantization


class OpenVinoPipeline(FormatPipeline):
    name = "OPENVINO"

    def is_supported(self) -> bool:
        try:
            import openvino
        except ImportError:
            return False
        return hasattr(openvino, "__version__")

    def run(self, context: PipelineContext) -> PipelineResult:
        try:
            from openvino.tools import mo
        except ImportError as exc:
            raise DependencyMissingError("openvino tools not available") from exc
        if context.request.quantization == Quantization.int8 and not context.request.calibration_dataset_id:
            raise CalibrationDataError("OpenVINO INT8 requires calibration_dataset_id")
        result_dir = context.output_dir
        xml_path = result_dir / "model.xml"
        bin_path = result_dir / "model.bin"
        mo.convert_model(
            input_model=str(context.onnx_path),
            output_dir=str(result_dir),
            model_name="model",
        )
        if not xml_path.exists() or not bin_path.exists():
            raise DependencyMissingError("OpenVINO conversion did not produce expected artifacts")
        return PipelineResult(success=True, artifact_path=xml_path, message="openvino ir ready")

