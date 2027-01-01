"""Pinned HF LLaVA-1.5 and a randomly initialized, CPU-sized LLaVA with identical APIs."""

import hashlib
import re
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from transformers import (
    AutoProcessor,
    CLIPImageProcessor,
    CLIPVisionConfig,
    LlamaConfig,
    LlavaConfig,
    LlavaForConditionalGeneration,
)

from .concepts import extract
from .core import Slots

MODEL = "llava-hf/llava-1.5-7b-hf"
REV = "b234b804b114d9e37bb655e11cbbb5f5e971b7a9"


def prepare_llava(processor, image, question):
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    batch = processor(text=prompt, images=image, return_tensors="pt")
    return batch


class Adapter(nn.Module):
    """Rank-16 q/v LoRA. The wrapped frozen module may also be a 4-bit linear."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, 16, bias=False)
        self.up = nn.Linear(16, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        return y + self.up(self.down(x.float())).to(y.dtype) if self.enabled else y


@dataclass
class Scene:
    bank: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    concepts: list
    words: torch.Tensor


class Backbone:
    def __init__(self, kind="tiny", nf4=False):
        self.kind, self.nf4 = kind, nf4
        if kind == "tiny":
            if nf4:
                raise ValueError("NF4 is for the CUDA model only")
            vision = CLIPVisionConfig(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                image_size=96,
                patch_size=4,
            )
            text = LlamaConfig(
                hidden_size=64,
                intermediate_size=128,
                vocab_size=128,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
                max_position_embeddings=2048,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
            )
            cfg = LlavaConfig(
                vision_config=vision,
                text_config=text,
                image_token_index=127,
                vision_feature_layer=-2,
                image_seq_length=576,
            )
            cfg._attn_implementation = "eager"
            self.model = LlavaForConditionalGeneration(cfg)
            self.processor = CLIPImageProcessor(
                size={"shortest_edge": 96}, crop_size={"height": 96, "width": 96}
            )
        elif kind == "llava":
            if not torch.cuda.is_available():
                raise RuntimeError("Use a CUDA host for 7B. No checkpoint was downloaded.")
            kwargs = {}
            if nf4:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    llm_int8_skip_modules=["multi_modal_projector", "vision_tower", "lm_head"],
                )
            self.processor = AutoProcessor.from_pretrained(MODEL, revision=REV)
            self.model = LlavaForConditionalGeneration.from_pretrained(
                MODEL,
                revision=REV,
                device_map={"": "cuda:0"},
                dtype=torch.float16,
                attn_implementation="eager",
                **kwargs,
            )
        else:
            raise ValueError(kind)
        self.model.eval().requires_grad_(False)
        self.lm = self.model.model.language_model
        self.embed = self.model.get_input_embeddings()
        self.device = self.embed.weight.device
        self.d = self.embed.embedding_dim
        self.slots = Slots(self.d, 32 if kind == "tiny" else 512).to(self.device)
        self.adapters = nn.ModuleList()
        for layer in self.lm.layers:
            for name in ("q_proj", "v_proj"):
                module = Adapter(getattr(layer.self_attn, name))
                module.down.to(self.device)
                module.up.to(self.device)
                setattr(layer.self_attn, name, module)
                self.adapters.append(module)
        self.calls = []
        self.lm.layers[0].register_forward_pre_hook(self._observe, with_kwargs=True)
        self.vision_calls = 0
        self.model.model.vision_tower.register_forward_pre_hook(self._vision)

    def _vision(self, *_):
        self.vision_calls += 1

    def _observe(self, _module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        self.calls.append(
            {"phase": self.phase, "layer0_rows": x.shape[1], "cached_rows": self.past}
        )

    @contextmanager
    def teacher(self):
        flags = [a.enabled for a in self.adapters]
        try:
            for a in self.adapters:
                a.enabled = False
            yield
        finally:
            for a, enabled in zip(self.adapters, flags):
                a.enabled = enabled

    def ids(self, text):
        if self.kind == "tiny":
            # Synthetic lexical IDs, only for structural checks and loss wiring.
            return [
                3 + int(hashlib.sha256(w.encode()).hexdigest()[:8], 16) % 124
                for w in re.findall(r"\w+|[^\w\s]", text.lower())
            ]
        return self.processor.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        if self.kind == "tiny":
            return " ".join(f"id{int(i)}" for i in ids)
        return self.processor.tokenizer.decode(ids, skip_special_tokens=True)

    def tokens(self, ids):
        return self.embed(torch.as_tensor(ids, dtype=torch.long, device=self.device))

    def prepare(self, image, question):
        if not question.strip() or "<image>" in question:
            raise ValueError("Supply one plain question")
        if self.kind == "tiny":
            pixels = self.processor(images=image, return_tensors="pt").pixel_values
            ids = [1] + self.ids("USER:") + [127] * 576 + self.ids(question + " ASSISTANT:")
        else:
            batch = prepare_llava(self.processor, image, question)
            pixels, ids = batch.pixel_values, batch.input_ids[0].tolist()
        positions = [i for i, x in enumerate(ids) if x == self.model.config.image_token_index]
        if len(positions) != 576 or positions[-1] - positions[0] != 575:
            raise ValueError("Expected 576 contiguous LLaVA-1.5 image positions")
        return (
            pixels.to(self.device, self.embed.weight.dtype),
            torch.tensor([ids], device=self.device),
            positions[0],
        )

    @torch.no_grad()
    def scene(self, image, question, mode="rules"):
        pixels, ids, start = self.prepare(image, question)
        (bank,) = self.model.model.get_image_features(pixel_values=pixels)
        if tuple(bank.shape) != (576, self.d):
            raise ValueError("Unexpected projected patch bank")
        phrases = extract(question, mode)
        words = [self.tokens(self.ids(p)).float().mean(0) for p in phrases]
        return Scene(
            bank,
            self.embed(ids[0, :start]),
            self.embed(ids[0, start + 576 :]),
            phrases,
            torch.stack(words) if words else bank.new_empty(0, self.d),
        )

    def forward(self, x, phase, cache=None, use_cache=False, attention=False, mask=None):
        self.phase, self.past = phase, 0 if cache is None else cache.get_seq_length()
        if self.past + len(x) > self.lm.config.max_position_embeddings:
            raise ValueError("Context length exceeded")
        out = self.lm(
            inputs_embeds=x.unsqueeze(0),
            attention_mask=mask,
            past_key_values=cache,
            use_cache=use_cache,
            output_attentions=attention,
            return_dict=True,
        )
        logits = self.model.lm_head(out.last_hidden_state[0, -1]).float()
        attn = out.attentions[-1] if attention else None
        return logits, attn, out.past_key_values

    def tunable(self):
        return {
            **{"slots." + k: p for k, p in self.slots.named_parameters()},
            **{"adapter." + k: p for k, p in self.adapters.named_parameters() if ".base." not in k},
        }


def pack(scene, read, variant="slots"):
    """Replace the image block; preserve chat delimiters and raster order."""
    bank = scene.bank if variant == "full" else scene.bank[read.keep]
    tokens = read.T.to(bank.dtype) if variant == "slots" else bank[:0]
    start = len(scene.before) + len(bank)
    return (
        torch.cat((scene.before, bank, tokens, scene.after)),
        list(range(start, start + len(tokens))),
    )
