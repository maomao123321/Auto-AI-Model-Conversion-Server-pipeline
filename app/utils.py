import hashlib
from pathlib import Path
from typing import Optional, Any

DEFAULT_OUTPUT_ROOT = Path("/tmp/mcp_outputs")


def sanitize_model_id(model_id: str) -> str:
    safe = model_id.replace("/", "_").replace(":", "_").replace(" ", "_")
    digest = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:8]
    return f"{safe}_{digest}"


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def measure_file_size_mb(path: Optional[Path]) -> Optional[float]:
    if not path or not path.exists():
        return None
    size_bytes = path.stat().st_size
    return round(size_bytes / (1024 * 1024), 4)


def estimate_parameter_size_mb(model: Any) -> float:
    import torch

    total = 0
    for param in model.parameters():
        total += param.nelement() * param.element_size()
    return round(total / (1024 * 1024), 4)


def resolve_output_directory(base: Optional[str], model_id: str, target_format: str) -> Path:
    root = Path(base) if base else DEFAULT_OUTPUT_ROOT
    tagged = sanitize_model_id(model_id)
    final_path = root / tagged / target_format.lower()
    return ensure_directory(final_path)

