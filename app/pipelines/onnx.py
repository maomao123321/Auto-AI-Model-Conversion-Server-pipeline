from app.pipelines.base import PipelineContext, PipelineResult, FormatPipeline


class OnnxPipeline(FormatPipeline):
    name = "ONNX"

    def run(self, context: PipelineContext) -> PipelineResult:
        return PipelineResult(success=True, artifact_path=context.onnx_path, message="onnx export ready")

