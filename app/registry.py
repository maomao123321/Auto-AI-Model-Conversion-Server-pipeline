from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class ModelSignature:
    loader: str
    processor: str
    default_inputs: List[str]
    default_outputs: List[str]
    default_sequence_length: int = 16
    default_image_size: int = 224
    modalities: List[str] = None


class ModelRegistry:
    def __init__(self) -> None:
        self._registry: Dict[str, ModelSignature] = {}
        self._bootstrap()

    def _bootstrap(self) -> None:
        self._registry.update(
            {
                "bert": ModelSignature(
                    loader="AutoModelForSequenceClassification",
                    processor="AutoTokenizer",
                    default_inputs=["input_ids", "attention_mask", "token_type_ids"],
                    default_outputs=["logits"],
                    modalities=["text"],
                ),
                "roberta": ModelSignature(
                    loader="AutoModelForSequenceClassification",
                    processor="AutoTokenizer",
                    default_inputs=["input_ids", "attention_mask"],
                    default_outputs=["logits"],
                    modalities=["text"],
                ),
                "deberta": ModelSignature(
                    loader="AutoModelForSequenceClassification",
                    processor="AutoTokenizer",
                    default_inputs=["input_ids", "attention_mask"],
                    default_outputs=["logits"],
                    modalities=["text"],
                ),
                "gpt2": ModelSignature(
                    loader="AutoModelForCausalLM",
                    processor="AutoTokenizer",
                    default_inputs=["input_ids", "attention_mask"],
                    default_outputs=["logits"],
                    modalities=["text"],
                ),
                "llama": ModelSignature(
                    loader="AutoModelForCausalLM",
                    processor="AutoTokenizer",
                    default_inputs=["input_ids", "attention_mask"],
                    default_outputs=["logits"],
                    modalities=["text"],
                ),
                "vit": ModelSignature(
                    loader="AutoModelForImageClassification",
                    processor="AutoImageProcessor",
                    default_inputs=["pixel_values"],
                    default_outputs=["logits"],
                    default_image_size=224,
                    modalities=["vision"],
                ),
                "swin": ModelSignature(
                    loader="AutoModelForImageClassification",
                    processor="AutoImageProcessor",
                    default_inputs=["pixel_values"],
                    default_outputs=["logits"],
                    default_image_size=224,
                    modalities=["vision"],
                ),
                "beit": ModelSignature(
                    loader="AutoModelForImageClassification",
                    processor="AutoImageProcessor",
                    default_inputs=["pixel_values"],
                    default_outputs=["logits"],
                    default_image_size=224,
                    modalities=["vision"],
                ),
                "clip": ModelSignature(
                    loader="AutoModel",
                    processor="AutoProcessor",
                    default_inputs=["input_ids", "attention_mask", "pixel_values"],
                    default_outputs=["logits_per_image", "logits_per_text"],
                    modalities=["multimodal"],
                ),
                "wav2vec2": ModelSignature(
                    loader="AutoModelForCTC",
                    processor="AutoProcessor",
                    default_inputs=["input_values", "attention_mask"],
                    default_outputs=["logits"],
                    modalities=["audio"],
                ),
                "hubert": ModelSignature(
                    loader="AutoModelForCTC",
                    processor="AutoProcessor",
                    default_inputs=["input_values", "attention_mask"],
                    default_outputs=["logits"],
                    modalities=["audio"],
                ),
                "whisper": ModelSignature(
                    loader="AutoModelForSpeechSeq2Seq",
                    processor="AutoProcessor",
                    default_inputs=["input_features", "decoder_input_ids"],
                    default_outputs=["logits"],
                    modalities=["audio"],
                ),
            }
        )

    def resolve(self, model_type: str, architectures: Optional[List[str]] = None) -> Optional[ModelSignature]:
        key = model_type.lower() if model_type else ""
        if key in self._registry:
            return self._registry[key]
        if architectures:
            for name in architectures:
                lower = name.lower()
                if lower in self._registry:
                    return self._registry[lower]
        for candidate, spec in self._registry.items():
            if candidate in key:
                return spec
        return None


registry = ModelRegistry()

