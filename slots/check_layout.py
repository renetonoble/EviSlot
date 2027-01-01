"""Optional shape-only check. Load only the real processor and config, never weights."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch._subclasses.fake_tensor import FakeTensorMode
from transformers import AutoProcessor, LlavaConfig, LlavaForConditionalGeneration

from .backbone import MODEL, REV, prepare_llava
from .concepts import extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Optional offline directory of processor/config files")
    args = parser.parse_args()
    location = args.config or MODEL
    kwargs = {"local_files_only": True} if args.config else {"revision": REV}
    proc = AutoProcessor.from_pretrained(location, **kwargs)
    cfg = LlavaConfig.from_pretrained(location, **kwargs)
    cfg._attn_implementation = "eager"
    question = "Is there a cat?"
    with Image.open(Path("pilot/cat-yes.png")) as im:
        batch = prepare_llava(proc, im, question)
        reference = proc(
            text="USER: <image>\nIs there a cat? ASSISTANT:", images=im, return_tensors="pt"
        )
    assert torch.equal(batch.input_ids, reference.input_ids)
    n = int((batch.input_ids == cfg.image_token_index).sum())
    assert n == 576
    length = batch.input_ids.numel() - n + 150 + len(extract(question)) + 4
    shape = batch.pixel_values.shape
    with FakeTensorMode():
        model = LlavaForConditionalGeneration(cfg)
        (bank,) = model.model.get_image_features(pixel_values=torch.empty(shape))
        assert tuple(bank.shape) == (576, 4096)
        outputs = model.model.language_model(
            inputs_embeds=torch.empty(1, length, 4096), output_attentions=True, use_cache=True
        )
        assert outputs.past_key_values.get_seq_length() == length
        print(
            json.dumps(
                dict(
                    status="real processor, fake tensor shapes only, no pretrained weights",
                    image_ids=n,
                    prompt_ids=batch.input_ids.numel(),
                    pixels=list(shape),
                    bank=list(bank.shape),
                    hidden=list(outputs.last_hidden_state.shape),
                    last_attention=list(outputs.attentions[-1].shape),
                )
            )
        )


if __name__ == "__main__":
    main()
