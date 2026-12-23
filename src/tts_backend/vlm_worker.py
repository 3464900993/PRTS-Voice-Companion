"""On-demand isolated InternVL2.5-1B fp16 subprocess worker for L3 unknown-NPC gender detection (Spec §3.3).

Exits immediately after returning JSON so 100% of its ~1.8GB VRAM is released back to the game.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def analyze_portrait(image_path: Path, model_dir: Path, device_mode: str = "auto") -> dict:
    import torch
    from PIL import Image
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    from transformers import AutoModel, AutoTokenizer, PreTrainedModel

    # Compatibility shim for InternVL2.5 custom code on transformers 5.x (model dir stays read-only)
    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = property(
            lambda self: getattr(self, "_all_tied_weights_keys", {}),
            lambda self, v: setattr(self, "_all_tied_weights_keys", v),
        )

    use_cuda = False
    if device_mode != "cpu" and torch.cuda.is_available():
        try:
            _ = float((torch.zeros(2, device="cuda") + 1.0).sum().item())
            use_cuda = True
        except Exception:
            use_cuda = False

    dtype = torch.float16 if use_cuda else torch.float32
    device = "cuda" if use_cuda else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, use_fast=False)
    try:
        model = AutoModel.from_pretrained(
            str(model_dir),
            dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).eval().to(device)
    except Exception:
        if use_cuda:
            # Automatic OOM fallback to CPU fp32
            torch.cuda.empty_cache()
            device = "cpu"
            dtype = torch.float32
            model = AutoModel.from_pretrained(
                str(model_dir),
                dtype=dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            ).eval().to("cpu")
        else:
            raise

    def _to_rgb_clean(im: Image.Image) -> Image.Image:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (235, 235, 235, 255))
            return Image.alpha_composite(bg, rgba).convert("RGB")
        return im.convert("RGB")

    transform = T.Compose([
        T.Lambda(_to_rgb_clean),
        T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    img = Image.open(image_path)
    pixel_values = transform(img).unsqueeze(0).to(dtype=dtype, device=device)

    prompt = (
        "图中的二次元角色是女性还是男性？"
        "如果图中只有纯黑剪影或没有人物，请回答未知。"
        "只回答一个字：女、男或未知。"
    )
    with torch.inference_mode():
        raw = str(
            model.chat(
                tokenizer,
                pixel_values,
                prompt,
                {"max_new_tokens": 6, "do_sample": False},
            )
        ).strip()

    gender = "unknown"
    masked = False
    if "女" in raw and "男" not in raw:
        gender = "female"
    elif "男" in raw and "女" not in raw:
        gender = "male"
    elif "黑" in raw or "剪影" in raw:
        masked = True

    return {"gender": gender, "masked_or_silhouette": masked, "raw": raw, "device": device}


def main() -> int:
    parser = argparse.ArgumentParser(description="On-demand InternVL2.5-1B portrait gender worker")
    parser.add_argument("--image", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    try:
        res = analyze_portrait(Path(args.image), Path(args.model_dir), device_mode=args.device)
        print("__VLM_JSON__" + json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        print("__VLM_JSON__" + json.dumps({"gender": "unknown", "masked_or_silhouette": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
