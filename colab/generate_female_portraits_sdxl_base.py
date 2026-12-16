# -*- coding: utf-8 -*-
"""呂后・虞美人の劇画設定画を SDXL base + IP-Adapter で生成する補助スクリプト。

Animagine XL はどうしてもアニメ顔に寄るため、この2人だけは SDXL base
(stabilityai/stable-diffusion-xl-base-1.0) で中国歴史画寄りの女性像を生成する。
Colab で Cell 1〜4 実行後に実行し、生成候補 characters/_female_tests/base2_*.png から
採用した画像を characters/<id>/sheet.png にコピーする。
"""
import time
from pathlib import Path
from PIL import Image
import torch
from style_presets import apply_manga_monochrome
from compel import Compel, ReturnedEmbeddingsType

MANGA_ROOT = Path(globals().get("MANGA_ROOT", "/content/drive/MyDrive/史書/資治通鑑/manga"))
try:
    globals()["pipe"] = None
    import gc
    gc.collect()
    torch.cuda.empty_cache()
except Exception:
    pass

from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
print("LOADING_SDXL_BASE", flush=True)
sdxl = StableDiffusionXLPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
sdxl.scheduler = EulerAncestralDiscreteScheduler.from_config(sdxl.scheduler.config)
sdxl.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter_sdxl.safetensors")
sdxl.vae.enable_slicing()
sdxl.vae.enable_tiling()
sdxl.to("cuda")
compel = Compel(
    tokenizer=[sdxl.tokenizer, sdxl.tokenizer_2],
    text_encoder=[sdxl.text_encoder, sdxl.text_encoder_2],
    returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
    requires_pooled=[False, True],
    truncate_long_prompts=False,
    device="cuda",
)

style = Image.open(MANGA_ROOT / "works" / "vol06" / "style_ref.png").convert("RGB")
style_crop = style.crop((int(style.width * 0.26), 0, style.width, style.height))
NEG = "(color)1.3, (anime)1.8, (cartoon)1.5, (big eyes)1.6, (cute)1.6, (moe)1.6, (young girl)1.5, (teenager)1.5, (child)1.4, (photograph)1.4, (photorealistic)1.3, (3d)1.4, (cosplay)1.4, (modern clothes)1.4, (glasses)1.3, (beard)1.6, (mustache)1.6, (facial hair)1.6, (old man)1.7, (man)1.7, (male)1.7, (1boy)1.7, (2boys)1.7, (two people)1.7, (couple)1.6, (extra person)1.7, (background character)1.7, (crowd)1.7, (multiple people)1.7, (speech bubble)1.5, (text)1.5, (kanji)1.5, (open book)1.5, (book)1.5, (border)1.5, (frame)1.5, (watermark)1.4, (european crown)1.4, (tiara)1.4"
PAIR = {
    "lv_hou": "(mature middle-aged Chinese woman around forty-five:1.35), (feminine middle-aged face:1.2), (sharp narrow eyes:1.25), (heavy eyebrows:1.25), (stern severe expression:1.3), (fine age lines:1.15), (black Han dynasty royal robe with crossed right-over-left collar and red trim:1.25), (high hair bun with jade hairpins:1.2)",
    "yu_ji": "(beautiful adult Chinese woman around thirty:1.35), (feminine refined face:1.2), (sorrowful sharp eyes:1.25), (elegant severe expression:1.25), (dark Han dynasty curved-hem shenyi robe with crossed right-over-left collar and wide sleeves:1.25), (high hair bun with jade hairpin:1.2)",
}
outdir = MANGA_ROOT / "characters" / "_female_tests"
outdir.mkdir(parents=True, exist_ok=True)
for cid, subj in PAIR.items():
    for scale in (0.0, 0.15):
        prompt = (
            f"{subj}, (monochrome:1.3), (greyscale:1.25), (gekiga:1.45), (seinen manga:1.4), "
            f"(1980s historical manga:1.35), (realistic facial proportions:1.3), (harsh black ink lineart:1.4), "
            f"(heavy ink shading:1.3), (detailed folds:1.25), single character, solo, alone, one woman only, "
            f"no other people, bust portrait, head and shoulders visible, full head and hair bun in frame, "
            f"looking at viewer, centered composition, plain white background, hands out of frame, "
            f"ancient Chinese historical manga, detailed folds, dramatic shading, high contrast ink, masterpiece, best quality"
        )
        c1, p1 = compel(prompt)
        nc1, np1 = compel(NEG)
        m = max(c1.shape[1], nc1.shape[1])
        if c1.shape[1] < m: c1 = torch.nn.functional.pad(c1, (0, 0, 0, m - c1.shape[1]))
        if nc1.shape[1] < m: nc1 = torch.nn.functional.pad(nc1, (0, 0, 0, m - nc1.shape[1]))
        sdxl.set_ip_adapter_scale(scale)
        seed = 996000 + (0 if cid == "lv_hou" else 100) + int(scale * 100)
        out = outdir / f"base2_{cid}_{int(scale * 100):03d}.png"
        t0 = time.time()
        print(f"[FEMALE_BASE] {cid} scale={scale} seed={seed}", flush=True)
        with torch.no_grad():
            img = sdxl(
                prompt_embeds=c1, pooled_prompt_embeds=p1,
                negative_prompt_embeds=nc1, negative_pooled_prompt_embeds=np1,
                ip_adapter_image=style_crop,
                width=1024, height=1024, num_inference_steps=28, guidance_scale=6.5,
                generator=torch.Generator(device="cuda").manual_seed(seed),
            ).images[0]
        img.save(out, format="PNG")
        apply_manga_monochrome(out, black_point=0, white_point=216, gamma=0.80, keep_raw=False)
        print(f"  saved {out.name} {time.time()-t0:.1f}s", flush=True)
print("FEMALE_BASE_DONE: copy chosen base2_<cid>_015.png to characters/<cid>/sheet.png", flush=True)
