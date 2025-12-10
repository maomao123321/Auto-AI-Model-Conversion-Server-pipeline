from typing import Dict, List

import torch
from transformers import AutoFeatureExtractor, AutoImageProcessor, AutoProcessor, AutoTokenizer

from app.registry import ModelSignature
from app.schemas import InputTensorSpec, OptimizationRequest


def _resolve_processor(processor_name: str, model_id: str):
    if processor_name == "AutoTokenizer":
        return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if processor_name == "AutoImageProcessor":
        return AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)
    if processor_name == "AutoFeatureExtractor":
        return AutoFeatureExtractor.from_pretrained(model_id, trust_remote_code=True)
    return AutoProcessor.from_pretrained(model_id, trust_remote_code=True)


def infer_input_specs(request: OptimizationRequest, signature: ModelSignature):
    if request.input_specs:
        return request.input_specs
    processor = _resolve_processor(signature.processor, request.model_id)
    names = []
    if hasattr(processor, "model_input_names") and processor.model_input_names:
        names = list(processor.model_input_names)
    elif signature.default_inputs:
        names = list(signature.default_inputs)
    specs: List[InputTensorSpec] = []
    for name in names:
        shape = _shape_for(name, request, signature)
        dtype = _dtype_for(name)
        specs.append(InputTensorSpec(name=name, shape=shape, dtype=dtype))
    return specs


def _shape_for(name: str, request: OptimizationRequest, signature: ModelSignature) -> List[int]:
    batch = request.batch_size
    length = request.sequence_length
    size = signature.default_image_size
    if name in {"input_ids", "attention_mask", "token_type_ids", "decoder_input_ids"}:
        return [batch, length]
    if name == "pixel_values":
        return [batch, 3, size, size]
    if name == "pixel_mask":
        return [batch, size, size]
    if name == "input_values":
        return [batch, length * 320]
    if name == "input_features":
        return [batch, 80, max(length * 4, 300)]
    return [batch, length]


def _dtype_for(name: str) -> str:
    if name in {"input_ids", "decoder_input_ids", "token_type_ids"}:
        return "int64"
    if name in {"attention_mask", "pixel_mask"}:
        return "int64"
    return "float32"


def generate_dummy_tensors(specs: List[InputTensorSpec]) -> Dict[str, torch.Tensor]:
    tensors: Dict[str, torch.Tensor] = {}
    for spec in specs:
        dtype = _torch_dtype(spec.dtype)
        shape = [max(dim, 1) for dim in spec.shape]
        if dtype == torch.int64:
            tensor = torch.randint(low=0, high=10, size=shape, dtype=dtype)
        else:
            tensor = torch.randn(shape, dtype=dtype)
            if spec.name == "pixel_values":
                tensor = torch.clamp(tensor, 0, 1)
        tensors[spec.name] = tensor
    return tensors


def _torch_dtype(name: str):
    if name == "int64":
        return torch.int64
    if name == "float16":
        return torch.float16
    return torch.float32

