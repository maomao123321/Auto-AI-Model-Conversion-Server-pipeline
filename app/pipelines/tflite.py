from pathlib import Path
from typing import Iterable, Dict

import torch

from app.errors import CalibrationDataError, DependencyMissingError
from app.pipelines.base import FormatPipeline, PipelineContext, PipelineResult
from app.schemas import Quantization
from app.utils import ensure_directory


class TFLitePipeline(FormatPipeline):
    name = "TFLITE"

    def is_supported(self) -> bool:
        try:
            import tensorflow as tf
            import onnx
            from onnx_tf import backend
        except ImportError:
            return False
        return hasattr(tf, "lite") and hasattr(onnx, "__version__") and hasattr(backend, "prepare")

    def run(self, context: PipelineContext) -> PipelineResult:
        try:
            import tensorflow as tf
            import onnx
            from onnx_tf import backend
        except ImportError as exc:
            raise DependencyMissingError("TensorFlow or onnx-tf not available") from exc
        if context.request.quantization == Quantization.int8 and not context.calibration_samples:
            raise CalibrationDataError("TFLite INT8 requires calibration samples")
        tf_dir = ensure_directory(context.output_dir / "tf_graph")
        onnx_model = onnx.load(str(context.onnx_path))
        tf_rep = backend.prepare(onnx_model)
        tf_rep.export_graph(str(tf_dir))
        converter = tf.lite.TFLiteConverter.from_saved_model(str(tf_dir))
        if context.request.quantization == Quantization.int8:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = _representative_dataset(context.calibration_samples)
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        elif context.request.quantization == Quantization.fp16:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()
        output_path = context.output_dir / "model.tflite"
        with open(output_path, "wb") as handle:
            handle.write(tflite_model)
        return PipelineResult(success=True, artifact_path=output_path, message="tflite model ready")


def _representative_dataset(samples: Iterable[Dict[str, torch.Tensor]]):
    def generator():
        for batch in samples:
            yield {name: tensor.numpy() for name, tensor in batch.items()}

    return generator

