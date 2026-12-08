"""Optional, maintainer-only fixture capture from the OFFICIAL PyTorch Jeveration implementation.

NOT part of the .NET sample's runtime. Run it from a checkout of Carol-lyh/Jeveration at
cf74be36efe522bdf49adc3326fe233190731812 (on PYTHONPATH), CPU float32, with an external environment:

    python pytorch_reference.py capture --weights <jeveration.pt> --decoder <decoder512.pt> --out <external-dir>
    (then run the C# comparer: dotnet run --project tools/Jeveration.PyTorchCompare -- <external-dir>)
    python pytorch_reference.py compose --out <external-dir>

`capture` calls the unmodified JeverationPipeline.text_to_image and only wraps (never replaces) the random-state draw and
the logits computation to record their actual values. PyTorch samples codes with torch.multinomial, so there is no
PyTorch Gumbel tensor; an extra Gumbel tensor is drawn from a separate generator and applied to BOTH implementations'
logits so the Gumbel-max sampler can be compared on equal noise.
"""
import argparse
import json
import os

import numpy as np

PROMPTS = [
    "A red fox in a snowy forest.",
    "An oil painting of sunflowers in a blue ceramic vase",
    "A lighthouse on a rocky coast at sunset.",
    "A bowl of ramen with a soft-boiled egg, studio lighting.",
]
SEED = 42
GUMBEL_SEED = 1234


def capture(a):
    import torch
    import jeveration.model as model_module
    from jeveration import JeverationPipeline

    pipe = JeverationPipeline(a.weights, decoder=a.decoder, device="cpu")
    model, codec = pipe.model, pipe.codec
    os.makedirs(a.out, exist_ok=True)
    model.codebook_std.float().numpy().astype("<f4").tofile(os.path.join(a.out, "pt-codebook_std.bin"))
    model.mask_emb.detach().float().numpy().astype("<f4").tofile(os.path.join(a.out, "pt-mask_emb.bin"))

    seen = {}
    real_draw, real_logits = model_module.sample_random_state, type(model).code_logits

    def draw(*args, **kwargs):
        state, t = real_draw(*args, **kwargs)
        seen["state"], seen["t"] = state.clone(), t.clone()
        return state, t

    def logits(self, *args, **kwargs):
        out = real_logits(self, *args, **kwargs)
        seen["logits"] = out.detach().float().clone()
        return out

    model_module.sample_random_state = draw
    type(model).code_logits = logits
    manifest = []
    try:
        for i, prompt in enumerate(PROMPTS):
            case = os.path.join(a.out, f"case{i}")
            os.makedirs(case, exist_ok=True)
            ids, _ = pipe.ptok([prompt])
            clip_ids = codec.clip_tokenizer([prompt])
            images, codes = pipe.text_to_image([prompt], pipe.generator(SEED), return_codes=True)
            g = torch.Generator().manual_seed(GUMBEL_SEED + i)
            u = torch.rand((128, 8192), generator=g, dtype=torch.float64).clamp_(1e-12, 1 - 1e-12)
            gumbel = (-torch.log(-torch.log(u))).float()
            pt_logits = seen["logits"].view(128, 8192)
            seen["state"].float().reshape(-1).numpy().astype("<f4").tofile(os.path.join(case, "state.bin"))
            pt_logits.numpy().astype("<f4").tofile(os.path.join(case, "logits.bin"))
            gumbel.numpy().astype("<f4").tofile(os.path.join(case, "gumbel.bin"))
            np.ascontiguousarray(images[0], dtype=np.uint8).tofile(os.path.join(case, "image.rgb"))
            meta = {
                "prompt": prompt, "seed": SEED, "t": float(seen["t"].item()),
                "qwen_ids": ids[0].tolist(), "clip_ids": clip_ids[0].tolist(),
                "codes_multinomial": codes[0].tolist(),
                "codes_argmax": pt_logits.argmax(-1).tolist(),
                "codes_gumbel": (pt_logits.double() + gumbel.double()).argmax(-1).tolist(),
            }
            with open(os.path.join(case, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f)
            manifest.append(f"case{i}")
            print(f"case{i}: captured", flush=True)
    finally:
        model_module.sample_random_state, type(model).code_logits = real_draw, real_logits
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f)


def compose(a):
    from PIL import Image, ImageDraw
    cases = json.load(open(os.path.join(a.out, "manifest.json"), encoding="utf-8"))
    cols = [("image.rgb", "PyTorch official"), ("cs-decode-pt-codes.rgb", "C# decoder, PyTorch codes"),
            ("cs-gumbel-codes.rgb", "C# logits + shared Gumbel"), ("cs-seeded.rgb", "C# seeded run (own RNG)")]
    size, label = 256, 18
    sheet = Image.new("RGB", (size * len(cols), (size + label) * len(cases)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, case in enumerate(cases):
        for c, (name, title) in enumerate(cols):
            raw = np.fromfile(os.path.join(a.out, case, name), dtype=np.uint8).reshape(512, 512, 3)
            sheet.paste(Image.fromarray(raw).resize((size, size), Image.BICUBIC), (c * size, r * (size + label) + label))
            draw.text((c * size + 4, r * (size + label) + 3), f"{case}: {title}", fill="black")
    path = os.path.join(a.out, "side-by-side.png")
    sheet.save(path)
    print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["capture", "compose"])
    p.add_argument("--weights")
    p.add_argument("--decoder")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    capture(args) if args.mode == "capture" else compose(args)
