from dataclasses import dataclass, field
from typing import Any

import torch
from jaxtyping import BFloat16, Float
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

Messages = list[dict[str, str]]


@dataclass
class ModelSpec:
    name: str
    hf_id: str
    template_kwargs: dict[str, Any] = field(default_factory=dict)


class ModelWrapper:
    def __init__(self, spec: ModelSpec, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        """Load one model and its tokenizer, set up for left-padded batching."""
        self.spec = spec
        self.tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(spec.hf_id, dtype=dtype, device_map=device)
        self.model.eval()

    @property
    def num_layers(self) -> int:
        """Number of transformer blocks in the language model."""
        return self.model.config.get_text_config().num_hidden_layers

    def cached_layers(self, stride: int) -> list[int]:
        """Block indices to cache: every `stride`-th block, ending at the last one."""
        return list(range(self.num_layers - 1, -1, -stride))[::-1]

    def render(self, messages: Messages) -> str:
        """Render a conversation with the model's chat template, ending at the generation prompt."""
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.spec.template_kwargs
        )

    def _encode(self, texts: list[str]) -> dict[str, Tensor]:
        """Tokenize rendered prompts into a left-padded batch on the model's device."""
        # the rendered template already contains BOS, so don't add it a second time
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        return enc.to(self.model.device)

    @torch.no_grad()
    def last_token_states(
        self,
        conversations: list[Messages],
        layers: list[int],
        batch_size: int = 8,
        logit_token_ids: list[int] | None = None,
    ) -> tuple[BFloat16[Tensor, "n layers d"], Float[Tensor, "n t"] | None]:
        """Residual-stream block outputs at the last prompt token, plus optional next-token logits for chosen ids."""
        states, logits = [], []
        for start in tqdm(range(0, len(conversations), batch_size), desc=f"{self.spec.name} states"):
            texts = [self.render(c) for c in conversations[start : start + batch_size]]
            out = self.model(**self._encode(texts), output_hidden_states=True)
            # hidden_states[0] is the embedding output, so block i's output sits at index i + 1;
            # with left padding the last prompt token is always at position -1
            states.append(torch.stack([out.hidden_states[i + 1][:, -1] for i in layers], dim=1).cpu())
            if logit_token_ids is not None:
                logits.append(out.logits[:, -1, logit_token_ids].float().cpu())
        return torch.cat(states), (torch.cat(logits) if logit_token_ids is not None else None)

    @torch.no_grad()
    def generate(
        self,
        conversations: list[Messages],
        max_new_tokens: int = 256,
        num_samples: int = 1,
        temperature: float = 0.0,
        batch_size: int = 8,
    ) -> list[list[str]]:
        """Generate `num_samples` responses per conversation (greedy when temperature is 0)."""
        sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        responses: list[list[str]] = []
        for start in tqdm(range(0, len(conversations), batch_size), desc=f"{self.spec.name} generate"):
            enc = self._encode([self.render(c) for c in conversations[start : start + batch_size]])
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                num_return_sequences=num_samples,
                pad_token_id=self.tokenizer.pad_token_id,
                **sampling,
            )
            texts = self.tokenizer.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            # generate() returns the samples for one prompt as consecutive rows
            responses.extend(texts[i : i + num_samples] for i in range(0, len(texts), num_samples))
        return responses
