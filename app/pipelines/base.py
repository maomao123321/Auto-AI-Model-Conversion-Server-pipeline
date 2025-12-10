from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.schemas import OptimizationRequest


@dataclass
class PipelineContext:
    request: OptimizationRequest
    model: object
    onnx_path: Path
    output_dir: Path
    calibration_samples: Optional[List[Dict[str, Any]]] = None


@dataclass
class PipelineResult:
    success: bool
    artifact_path: Optional[Path]
    message: str
    warnings: Optional[list] = None


class FormatPipeline:
    name: str

    def is_supported(self) -> bool:
        return True

    def run(self, context: PipelineContext) -> PipelineResult:
        raise NotImplementedError

