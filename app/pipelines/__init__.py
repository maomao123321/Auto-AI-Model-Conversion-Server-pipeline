from typing import Dict, Type

from app.pipelines.base import FormatPipeline
from app.pipelines.coreml import CoreMLPipeline
from app.pipelines.onnx import OnnxPipeline
from app.pipelines.openvino import OpenVinoPipeline
from app.pipelines.qnn import QNNPipeline
from app.pipelines.tensorrt import TensorRTPipeline
from app.pipelines.tflite import TFLitePipeline
from app.schemas import TargetFormat


PIPELINE_MAP: Dict[TargetFormat, Type[FormatPipeline]] = {
    TargetFormat.onnx: OnnxPipeline,
    TargetFormat.tensorrt: TensorRTPipeline,
    TargetFormat.coreml: CoreMLPipeline,
    TargetFormat.openvino: OpenVinoPipeline,
    TargetFormat.tflite: TFLitePipeline,
    TargetFormat.qnn: QNNPipeline,
}


def get_pipeline(target: TargetFormat) -> FormatPipeline:
    factory = PIPELINE_MAP.get(target)
    if not factory:
        raise ValueError(f"Unsupported format {target}")
    return factory()

