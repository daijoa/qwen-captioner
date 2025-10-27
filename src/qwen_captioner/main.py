# qwen_captioner/main.py
import os
import glob
from typing import List

import typer
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq

app = typer.Typer(add_completion=False, help="Batch-caption images in English with Qwen2.5-VL.")


DEFAULT_PROMPT = (
    "Describe the image concisely in English for dataset captions. "
    "Output short factual keywords or phrases separated by commas. "
    "Do not write full sentences or use verbs. "
    "Do not mention any character names in your description."
)


def _pick_device() -> str:
    """Prefer Apple Silicon (MPS) -> CUDA -> CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resize_for_safety(img: Image.Image, max_side: int = 1280, max_megapixels: float = 2.0) -> Image.Image:
    """
    Prevent excessive memory by limiting size.
    - max_side: limit on longer edge in pixels
    - max_megapixels: total pixels upper bound (in megapixels)
    """
    w, h = img.size
    # 1) longer side cap
    scale1 = min(1.0, max_side / max(w, h))
    # 2) pixel count cap
    max_pixels = max_megapixels * 1_000_000
    scale2 = (max_pixels / (w * h)) ** 0.5 if (w * h) > max_pixels else 1.0

    scale = min(scale1, scale2)
    if scale < 1.0:
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        img = img.resize((new_w, new_h), Image.BICUBIC)
    return img


def find_images(in_dir: str, pattern_csv: str) -> List[str]:
    patterns = [p.strip() for p in pattern_csv.split(",") if p.strip()]
    paths: List[str] = []
    for pat in patterns:
        paths.extend(glob.glob(os.path.join(in_dir, pat)))
    return sorted(list(dict.fromkeys(paths)))


def load_model(model_id: str):
    device = _pick_device()
    # mps/cuda -> fp16, cpu -> fp32
    dtype = torch.float16 if device in {"mps", "cuda"} else torch.float32

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    # On MPS, avoid device_map="auto" and move explicitly.
    model = AutoModelForVision2Seq.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        device_map=None if device == "mps" else ("auto" if device == "cuda" else None),
    )
    model.to(device)
    return processor, model, device


def caption_one(
    processor,
    model,
    device: str,
    img_path: str,
    prompt: str,
    max_new_tokens: int,
    max_side: int,
    max_megapixels: float,
) -> str:
    img = Image.open(img_path).convert("RGB")
    img = _resize_for_safety(img, max_side=max_side, max_megapixels=max_megapixels)

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": [{"type": "image", "image": img}]},
    ]

    chat_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,  # assistant 응답만 생성하도록 프롬프트 끝에 넣음
    )

    inputs = processor(text=[chat_text], images=[img], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 디코딩에 필요한 토크나이저
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
            pad_token_id=getattr(tokenizer, "eos_token_id", None),  # 경고 방지
        )

    # 🔑 입력 길이 이후(=새로 생성된 부분)만 디코딩
    input_len = inputs["input_ids"].shape[-1]
    gen_tokens = out[0][input_len:]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    # 혹시 남을 수 있는 역할 태그/접두어 방지용 후처리(옵션)
    for bad in ("assistant\n", "assistant:", "Assistant:", "ASSISTANT:"):
        if text.startswith(bad):
            text = text[len(bad):].lstrip()

    return text


@app.command()
def caption(
    in_dir: str = typer.Option(..., "--in-dir", help="Directory containing images."),
    model: str = typer.Option("Qwen/Qwen2.5-VL-7B-Instruct", "--model", help="HF model id."),
    pattern: str = typer.Option("*.jpg,*.jpeg,*.png,*.webp", "--pattern", help="Comma-separated glob patterns."),
    prompt: str = typer.Option(DEFAULT_PROMPT, "--prompt", help="Prompt text for captioning (English)."),
    max_new_tokens: int = typer.Option(160, "--max-new-tokens", min=8, max=1024, help="Max new tokens to generate."),
    prefix: str = typer.Option("", "--prefix", help="Text to prepend to every caption."),
    suffix: str = typer.Option("", "--suffix", help="Text to append to every caption."),
    skip_existing: bool = typer.Option(False, "--skip-existing", help="Skip if paired .txt already exists."),
    max_side: int = typer.Option(1280, "--max-side", help="Limit the longer side of the image (px)."),
    max_megapixels: float = typer.Option(2.0, "--max-mp", help="Limit total pixels in megapixels."),
):
    """
    Generate English captions for images and save alongside as .txt files (same basename).
    """
    os.makedirs(in_dir, exist_ok=True)
    imgs = find_images(in_dir, pattern)
    if not imgs:
        typer.secho("No images found. Check --in-dir and --pattern.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    typer.secho(f"Found {len(imgs)} images. Loading model: {model}", fg=typer.colors.CYAN)
    processor, model_obj, device = load_model(model)
    typer.secho(f"Model ready on device: {device}", fg=typer.colors.GREEN)

    ok, skipped, failed = 0, 0, 0
    for p in imgs:
        txt_path = os.path.splitext(p)[0] + ".txt"
        if skip_existing and os.path.exists(txt_path):
            skipped += 1
            typer.secho(f"[skip] {os.path.basename(p)} (caption exists)", fg=typer.colors.YELLOW)
            continue
        try:
            cap = caption_one(
                processor,
                model_obj,
                device,
                p,
                prompt,
                max_new_tokens,
                max_side,
                max_megapixels,
            )
            cap = f"{prefix}{cap}{suffix}".strip()
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(cap)
            ok += 1
            preview = (cap[:80] + "...") if len(cap) > 80 else cap
            typer.secho(f"[ok]  {os.path.basename(p)} -> {preview}", fg=typer.colors.GREEN)
        except Exception as e:
            failed += 1
            typer.secho(f"[err] {os.path.basename(p)} -> {e}", fg=typer.colors.RED)

    typer.secho(f"\nDone. ok={ok}, skipped={skipped}, failed={failed}", fg=typer.colors.CYAN)


if __name__ == "__main__":
    app()