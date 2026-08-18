from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from backend.schemas import DetectResponse, GenerateResponse, TokenResult


class TokenizerLike(Protocol):
    eos_token_id: int | None
    model_max_length: int

    def __call__(self, text: str, **kwargs: object) -> object: ...
    def decode(self, token_ids: list[int], **kwargs: object) -> str: ...


@dataclass(frozen=True, slots=True)
class WatermarkParameters:
    green_fraction: float = 0.25
    logit_bias: float = 2.0
    detection_threshold: float = 4.0

    def __post_init__(self) -> None:
        if not 0.0 < self.green_fraction < 1.0:
            raise ValueError("green_fraction must be between zero and one")
        if self.logit_bias <= 0.0:
            raise ValueError("logit_bias must be positive")


class GreenlistPartitioner:
    """Deterministically partitions a vocabulary from key + previous token."""

    def __init__(
        self,
        vocab_size: int,
        green_fraction: float,
        cache_size: int = 512,
    ) -> None:
        self.vocab_size = vocab_size
        self.green_size = max(1, int(vocab_size * green_fraction))
        self._cache_size = cache_size
        self._cache: OrderedDict[tuple[bytes, int], torch.Tensor] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key_digest(secret_key: str) -> bytes:
        return hashlib.sha256(secret_key.encode("utf-8")).digest()

    @staticmethod
    def key_fingerprint(secret_key: str) -> str:
        return hashlib.sha256(secret_key.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _seed(key_digest: bytes, previous_token_id: int) -> int:
        context = previous_token_id.to_bytes(8, "little", signed=False)
        digest = hashlib.blake2b(context, key=key_digest, digest_size=8).digest()
        return int.from_bytes(digest, "little") & 0x7FFF_FFFF_FFFF_FFFF

    def green_mask(self, key_digest: bytes, previous_token_id: int) -> torch.Tensor:
        cache_key = (key_digest, previous_token_id)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return cached

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self._seed(key_digest, previous_token_id))
        permutation = torch.randperm(self.vocab_size, generator=generator)
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        mask[permutation[: self.green_size]] = True

        with self._lock:
            self._cache[cache_key] = mask
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return mask


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cumulative > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    filtered = logits.clone()
    filtered[sorted_indices[remove]] = -torch.inf
    return filtered


class WatermarkEngine:
    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        parameters: WatermarkParameters | None = None,
    ) -> None:
        self.model_name = model_name
        self.parameters = parameters or WatermarkParameters()
        self.device = self._resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.partitioner = GreenlistPartitioner(
            vocab_size=len(self.tokenizer),
            green_fraction=self.parameters.green_fraction,
        )
        self._inference_lock = threading.Lock()

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        if requested != "auto":
            return torch.device(requested)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @property
    def context_limit(self) -> int:
        config_limit = int(getattr(self.model.config, "n_positions", 1024))
        return min(config_limit, int(self.tokenizer.model_max_length))

    def _is_canonical_extension(
        self, generated_ids: list[int], candidate: int
    ) -> bool:
        token_ids = [candidate] if not generated_ids else [generated_ids[-1], candidate]
        text = self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        canonical_ids: list[int] = self.tokenizer(
            text, add_special_tokens=False
        )["input_ids"]
        return canonical_ids == token_ids

    def generate(
        self,
        prompt: str,
        secret_key: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> GenerateResponse:
        started = time.perf_counter()
        encoded = self.tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"]
        max_prompt_tokens = max(1, self.context_limit - max_tokens)
        if input_ids.shape[1] > max_prompt_tokens:
            input_ids = input_ids[:, -max_prompt_tokens:]
        input_ids = input_ids.to(self.device)
        key_digest = self.partitioner.key_digest(secret_key)
        generated_ids: list[int] = []

        with self._inference_lock, torch.inference_mode():
            generated = input_ids
            past_key_values = None
            for _ in range(max_tokens):
                model_input = generated if past_key_values is None else generated[:, -1:]
                output = self.model(
                    input_ids=model_input,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                past_key_values = output.past_key_values
                logits = output.logits[0, -1].float()
                previous_token_id = int(generated[0, -1].item())
                green_mask = self.partitioner.green_mask(
                    key_digest, previous_token_id
                ).to(self.device)
                logits[green_mask] += self.parameters.logit_bias
                scaled_logits = logits / temperature

                def sample_canonical(probabilities: torch.Tensor) -> int | None:
                    remaining = probabilities.clone()
                    while bool(torch.any(remaining > 0)):
                        candidate = int(
                            torch.multinomial(remaining, num_samples=1).item()
                        )
                        if (
                            self.tokenizer.eos_token_id is not None
                            and candidate == self.tokenizer.eos_token_id
                        ):
                            return candidate
                        if self._is_canonical_extension(generated_ids, candidate):
                            return candidate
                        remaining[candidate] = 0
                    return None

                filtered_logits = apply_top_p(scaled_logits, top_p)
                next_token_id = sample_canonical(
                    torch.softmax(filtered_logits, dim=-1)
                )
                if next_token_id is None and top_p < 1.0:
                    next_token_id = sample_canonical(
                        torch.softmax(scaled_logits, dim=-1)
                    )

                if next_token_id is None:
                    raise RuntimeError(
                        "No round-trip-stable token remained after sampling filters."
                    )
                if next_token_id == self.tokenizer.eos_token_id:
                    break
                generated_ids.append(next_token_id)
                next_token = torch.tensor(
                    [[next_token_id]], dtype=generated.dtype, device=self.device
                )
                generated = torch.cat((generated, next_token), dim=1)

        text = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        canonical_ids: list[int] = self.tokenizer(
            text, add_special_tokens=False
        )["input_ids"]
        if canonical_ids != generated_ids:
            raise RuntimeError(
                "Generated token sequence was not stable after text round-trip."
            )
        return GenerateResponse(
            text=text,
            model=self.model_name,
            generated_tokens=len(generated_ids),
            elapsed_seconds=round(time.perf_counter() - started, 3),
            green_fraction=self.parameters.green_fraction,
            logit_bias=self.parameters.logit_bias,
            temperature=temperature,
            top_p=top_p,
            key_fingerprint=self.partitioner.key_fingerprint(secret_key),
        )

    def detect(self, text: str, secret_key: str) -> DetectResponse:
        token_ids: list[int] = self.tokenizer(
            text, add_special_tokens=False
        )["input_ids"]
        key_digest = self.partitioner.key_digest(secret_key)
        token_results: list[TokenResult] = []
        green_count = 0

        for index, token_id in enumerate(token_ids):
            token_text = self.tokenizer.decode(
                [token_id], clean_up_tokenization_spaces=False
            )
            if index == 0:
                token_results.append(
                    TokenResult(
                        index=index,
                        text=token_text,
                        token_id=token_id,
                        analyzed=False,
                        is_green=False,
                        detail="First token establishes context and is not scored.",
                    )
                )
                continue

            previous_id = token_ids[index - 1]
            is_green = bool(
                self.partitioner.green_mask(key_digest, previous_id)[token_id]
            )
            green_count += int(is_green)
            label = "green" if is_green else "red"
            token_results.append(
                TokenResult(
                    index=index,
                    text=token_text,
                    token_id=token_id,
                    analyzed=True,
                    is_green=is_green,
                    detail=(
                        f"Token #{index} · id {token_id} · {label} for "
                        f"previous token id {previous_id}"
                    ),
                )
            )

        analyzed = max(0, len(token_ids) - 1)
        gamma = self.parameters.green_fraction
        if analyzed:
            expected = analyzed * gamma
            variance = analyzed * gamma * (1.0 - gamma)
            z_score = (green_count - expected) / math.sqrt(variance)
            p_value = 0.5 * math.erfc(z_score / math.sqrt(2.0))
            observed_ratio = green_count / analyzed
        else:
            z_score = 0.0
            p_value = 1.0
            observed_ratio = 0.0

        return DetectResponse(
            detected=analyzed > 0 and z_score >= self.parameters.detection_threshold,
            z_score=round(z_score, 6),
            p_value=max(0.0, min(1.0, p_value)),
            confidence=max(0.0, min(1.0, 1.0 - p_value)),
            observed_green_ratio=observed_ratio,
            expected_green_ratio=gamma,
            analyzed_tokens=analyzed,
            green_tokens=green_count,
            threshold=self.parameters.detection_threshold,
            key_fingerprint=self.partitioner.key_fingerprint(secret_key),
            tokens=token_results,
        )
