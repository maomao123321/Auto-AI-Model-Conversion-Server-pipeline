from typing import Dict, List, Optional

import torch

from app.schemas import InputTensorSpec


def resolve_calibration_samples(dataset_id: Optional[str], specs: List[InputTensorSpec], limit: int = 32) -> Optional[List[Dict[str, torch.Tensor]]]:
    if not dataset_id:
        return None
    try:
        from datasets import load_dataset
    except ImportError:
        return None
    name, _, subset = dataset_id.partition(":")
    try:
        dataset = load_dataset(name, subset or None, split="train")
    except Exception:
        return None
    samples: List[Dict[str, torch.Tensor]] = []
    for index in range(min(limit, len(dataset))):
        record = dataset[index]
        tensors: Dict[str, torch.Tensor] = {}
        for spec in specs:
            value = record.get(spec.name)
            if value is None:
                tensors[spec.name] = _fallback_tensor(spec)
            else:
                tensors[spec.name] = _coerce_tensor(value, spec)
        samples.append(tensors)
    if not samples:
        return None
    return samples


def _coerce_tensor(value, spec: InputTensorSpec) -> torch.Tensor:
    try:
        tensor = torch.tensor(value)
        tensor = tensor.to(_dtype(spec.dtype))
        tensor = tensor.view(*spec.shape)
        return tensor
    except Exception:
        return _fallback_tensor(spec)


def _fallback_tensor(spec: InputTensorSpec) -> torch.Tensor:
    return torch.randn(spec.shape, dtype=_dtype(spec.dtype))


def _dtype(name: str):
    if name == "int64":
        return torch.int64
    if name == "float16":
        return torch.float16
    return torch.float32

