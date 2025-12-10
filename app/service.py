from pathlib import Path
from typing import Dict, List, Optional

import torch
import transformers
from transformers import AutoConfig

from app import calibration
from app.benchmark import BenchmarkRunner
from app.errors import CalibrationDataError, OptimizationError, UnsupportedFormatError
from app.input_builder import generate_dummy_tensors, infer_input_specs
from app.pipelines import get_pipeline
from app.pipelines.base import PipelineContext
from app.registry import registry, ModelSignature
from app.schemas import OptimizationRequest, OptimizationResponse, TargetFormat
from app.utils import estimate_parameter_size_mb, measure_file_size_mb, resolve_output_directory


class OptimizationService:
    def __init__(self) -> None:
        self.benchmark_runner = BenchmarkRunner()

    def optimize(self, request: OptimizationRequest) -> OptimizationResponse:
        try:
            return self._run(request)
        except OptimizationError as exc:
            return OptimizationResponse(
                success=False,
                status_message=str(exc),
                output_path=None,
                original_size_mb=None,
                optimized_size_mb=None,
                theoretical_speedup=None,
                metrics=self.benchmark_runner.execute(Path(""), request, None),
                warnings=[],
                diagnostics_path=None,
            )
        except Exception as exc:
            return OptimizationResponse(
                success=False,
                status_message=f"unexpected error: {exc}",
                output_path=None,
                original_size_mb=None,
                optimized_size_mb=None,
                theoretical_speedup=None,
                metrics=self.benchmark_runner.execute(Path(""), request, None),
                warnings=[],
                diagnostics_path=None,
            )

    def _run(self, request: OptimizationRequest) -> OptimizationResponse:
        config = AutoConfig.from_pretrained(request.model_id, trust_remote_code=True)
        signature = self._resolve_signature(config)
        if not signature:
            raise UnsupportedFormatError(f"model type {config.model_type} is not registered")
        model = self._load_model(request.model_id, signature.loader)
        input_specs = infer_input_specs(request, signature)
        dummy_inputs = generate_dummy_tensors(input_specs)
        outputs = self._dry_run(model, dummy_inputs)
        output_names = self._determine_outputs(signature, outputs)
        onnx_path = self._export_onnx(model, dummy_inputs, input_specs, output_names, request)
        calibration_samples = self._maybe_prepare_calibration(request, input_specs, dummy_inputs)
        pipeline = get_pipeline(request.target_format)
        output_dir = resolve_output_directory(request.output_directory, request.model_id, request.target_format.value)
        context = PipelineContext(
            request=request,
            model=model,
            onnx_path=onnx_path,
            output_dir=output_dir,
            calibration_samples=calibration_samples,
        )
        result = pipeline.run(context)
        original_size = estimate_parameter_size_mb(model)
        optimized_size = measure_file_size_mb(result.artifact_path)
        speedup = self._estimate_speedup(request.target_format, request.quantization.value if request.quantization else None)
        benchmark_samples = calibration_samples or self._expand_samples(dummy_inputs, request)
        metrics = self.benchmark_runner.execute(result.artifact_path or onnx_path, request, benchmark_samples)
        return OptimizationResponse(
            success=result.success,
            status_message=result.message,
            output_path=str(result.artifact_path) if result.artifact_path else str(onnx_path),
            original_size_mb=original_size,
            optimized_size_mb=optimized_size if optimized_size is not None else measure_file_size_mb(onnx_path),
            theoretical_speedup=speedup,
            metrics=metrics,
            warnings=result.warnings or [],
            diagnostics_path=None,
        )

    def _resolve_signature(self, config) -> Optional[ModelSignature]:
        architectures = getattr(config, "architectures", None)
        if architectures and isinstance(architectures, (list, tuple)):
            architectures = list(architectures)
        return registry.resolve(config.model_type, architectures)

    def _load_model(self, model_id: str, loader_name: str):
        loader = getattr(transformers, loader_name, None)
        if loader is None:
            raise UnsupportedFormatError(f"loader {loader_name} not found in transformers")
        model_cls = loader
        model = model_cls.from_pretrained(model_id, trust_remote_code=True)
        model.eval()
        return model

    def _dry_run(self, model, dummy_inputs: Dict[str, torch.Tensor]):
        with torch.no_grad():
            return model(**dummy_inputs)

    def _determine_outputs(self, signature: ModelSignature, outputs) -> List[str]:
        if signature.default_outputs:
            return signature.default_outputs
        if isinstance(outputs, torch.Tensor):
            return ["output_0"]
        if isinstance(outputs, (list, tuple)):
            return [f"output_{index}" for index in range(len(outputs))]
        if hasattr(outputs, "keys"):
            return list(outputs.keys())
        return ["output_0"]

    def _export_onnx(
        self,
        model,
        dummy_inputs: Dict[str, torch.Tensor],
        input_specs,
        output_names: List[str],
        request: OptimizationRequest,
    ) -> Path:
        onnx_dir = resolve_output_directory(request.output_directory, request.model_id, TargetFormat.onnx.value)
        onnx_path = onnx_dir / "model.onnx"
        input_names = [spec.name for spec in input_specs]
        dynamic_axes = {name: {0: "batch"} for name in input_names}
        for name in output_names:
            dynamic_axes[name] = {0: "batch"}
        model_cpu = model.to("cpu")
        wrapper = _OnnxWrapper(model_cpu, input_names)
        inputs = [dummy_inputs[name].detach().cpu() for name in input_names]
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                args=tuple(inputs),
                f=str(onnx_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=17,
                do_constant_folding=True,
            )
        return onnx_path

    def _maybe_prepare_calibration(
        self,
        request: OptimizationRequest,
        specs,
        dummy_inputs: Dict[str, torch.Tensor],
    ) -> Optional[List[Dict[str, torch.Tensor]]]:
        if not request.calibration_dataset_id:
            return None
        samples = calibration.resolve_calibration_samples(request.calibration_dataset_id, specs)
        if samples:
            return samples
        raise CalibrationDataError(f"calibration dataset {request.calibration_dataset_id} is unavailable")

    def _estimate_speedup(self, target_format: TargetFormat, quantization: Optional[str]) -> float:
        base = 1.0
        if quantization == "FP16":
            base += 0.4
        if quantization == "INT8":
            base += 0.8
        if target_format in {TargetFormat.tensorrt, TargetFormat.openvino, TargetFormat.qnn}:
            base += 0.3
        if target_format == TargetFormat.coreml:
            base += 0.2
        return round(base, 2)

    def _expand_samples(self, dummy_inputs: Dict[str, torch.Tensor], request: OptimizationRequest) -> List[Dict[str, torch.Tensor]]:
        total = max(request.benchmark.measurement_steps if request.benchmark else 1, 1)
        samples: List[Dict[str, torch.Tensor]] = []
        for _ in range(total):
            clone = {name: tensor.detach().clone() for name, tensor in dummy_inputs.items()}
            samples.append(clone)
        return samples


class _OnnxWrapper(torch.nn.Module):
    def __init__(self, model, input_names: List[str]):
        super().__init__()
        self.model = model
        self.input_names = input_names

    def forward(self, *inputs):
        kwargs = {name: tensor for name, tensor in zip(self.input_names, inputs)}
        return self.model(**kwargs)


service = OptimizationService()

