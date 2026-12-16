# -*- coding: utf-8 -*-
"""キャラクターLoRA学習用のバリエーション画像を設定画（sheet.png）から生成する。

Colab で generate_panels_sdxl.ipynb の Cell 1〜4 実行後に、
  exec(open('.../colab/prepare_character_lora_dataset.py', encoding='utf-8').read(), globals())
として実行する。生成先は characters/<id>/train/varNN.png（と varNN.txt）。
"""
import json
import time
from pathlib import Path
import sys

from PIL import Image
import torch

MANGA_ROOT = Path(globals().get("MANGA_ROOT", "/content/drive/MyDrive/史書/資治通鑑/manga"))
ENGINE_DIR = Path(globals().get("ENGINE_DIR", MANGA_ROOT / "engine"))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
from style_presets import build_panel_prompt, apply_manga_monochrome
from character_refs import load_registry

# 学習データを作る主要人物（必要に応じて編集）
TARGET_IDS = list(globals().get("LORA_DATASET_TARGETS_OVERRIDE", ["liu_bang", "liu_heng", "xiang_yu", "han_xin"]))
VARIANTS = [
    ("waist-up portrait, calm neutral expression, plain white background", "portrait, neutral expression"),
    ("three-quarter view portrait, confident expression, plain white background", "three-quarter view, confident"),
    ("close-up face portrait, stern expression, dramatic lighting", "close-up face, stern"),
    ("full body standing, neutral pose, plain white background", "full body standing"),
    ("pointing forward with one hand while speaking, waist-up", "pointing forward, speaking"),
    ("arms crossed, looking to the side, waist-up", "arms crossed"),
    ("side profile view, calm expression, plain white background", "side profile"),
    ("standing in an ancient Chinese palace corridor, serious expression", "palace corridor"),
    ("standing in a military tent, composed expression", "military tent"),
    ("looking over shoulder, robe hem flowing, dramatic lighting", "looking over shoulder"),
]
IMAGE_SIZE = 1024
NUM_STEPS = 28
GUIDANCE_SCALE = 6.5
BASE_SEED = 780000

ERA_NEGATIVE = (
    "(katana, curved sword, samurai armor, kabuto)1.4, "
    "(standing collar, mandarin collar, high neck collar, qing queue, braided queue)1.4, "
    "(spiked crown, pointed crown, european crown, western crown, medieval armor, huge pauldrons, shoulder pads, epaulets, cape)1.35, "
    "(christian cross, crucifix, cross symbol)1.35, (modern clothes, necktie, glasses)1.3, "
    "(tang dynasty, song dynasty, ming dynasty, qing dynasty, japanese kimono, japanese clothes, obi)1.3"
)
META_NEG = (
    "(speech bubble)1.55, (dialogue box)1.55, (text)1.55, (kanji)1.55, (japanese text)1.55, "
    "(lettering)1.45, (open book)1.55, (book)1.55, (scroll)1.45, (paper)1.45, "
    "(split panel)1.6, (comic panels)1.6, (inset panel)1.6, (multiple views)1.6, "
    "(framed portrait)1.6, (horizontal divider)1.6, (border)1.5, (watermark)1.4, (signature)1.4, "
    "(turban)1.55, (headband)1.45, (bandana)1.55, (loincloth)1.5, (toga)1.5, "
    "(bare shoulders)1.35, (sleeveless shirt)1.35, (simple white tunic)1.3"
)


def main():
    try:
        pipe.remove_all_hooks()
    except Exception:
        pass
    pipe.to("cuda")
    try:
        pipe.unet.to(memory_format=torch.channels_last)
        pipe.vae.to(memory_format=torch.channels_last)
    except Exception:
        pass
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from compel import Compel, ReturnedEmbeddingsType
    compel_long = Compel(
        tokenizer=[pipe.tokenizer, pipe.tokenizer_2],
        text_encoder=[pipe.text_encoder, pipe.text_encoder_2],
        returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
        requires_pooled=[False, True],
        truncate_long_prompts=False,
        device="cuda",
    )
    registry = load_registry(MANGA_ROOT)
    print(f"PREPARE_DATASET targets={TARGET_IDS} variants={len(VARIANTS)}", flush=True)
    t_all = time.time()
    for cid in TARGET_IDS:
        info = registry.get(cid)
        if not info:
            print("missing char", cid, flush=True)
            continue
        sheet = MANGA_ROOT / info.get("sheet", f"characters/{cid}/sheet.png")
        if not sheet.is_file():
            print("missing sheet", sheet, flush=True)
            continue
        ref_img = Image.open(sheet).convert("RGB")
        trigger = info.get("trigger", f"zztj_{cid}")
        appearance = str(info.get("appearance_en", cid))
        costume = str(info.get("costume_lock_en", ""))
        full_app = f"{appearance}, {costume}" if costume and costume.lower() not in appearance.lower() else appearance
        low = appearance.lower()
        head = "1girl" if any(w in low for w in ("woman", "empress", "queen", "princess", "girl", "noblewoman", "beauty", "consort", "dowager", "lady")) else "1boy"
        train_dir = sheet.parent / "train"
        train_dir.mkdir(exist_ok=True)
        for i, (scene, scene_short) in enumerate(VARIANTS, start=1):
            out = train_dir / f"var{i:02d}.png"
            tags = (
                f"{head}, {trigger}, {full_app}, {scene}, single character, solo, ancient Chinese historical manga, "
                "Han dynasty, clean ink lineart"
            )
            panel = {"sdxl_tags": tags, "neg_extra": META_NEG}
            prompts = build_panel_prompt({"era_negative": ERA_NEGATIVE, "cast": {}}, panel)
            pipe.set_ip_adapter_scale(0.36)
            c1, p1 = compel_long(prompts["full_prompt"])
            nc1, np1 = compel_long(prompts["negative"])
            max_len = max(c1.shape[1], nc1.shape[1])
            if c1.shape[1] < max_len:
                c1 = torch.nn.functional.pad(c1, (0, 0, 0, max_len - c1.shape[1]))
            if nc1.shape[1] < max_len:
                nc1 = torch.nn.functional.pad(nc1, (0, 0, 0, max_len - nc1.shape[1]))
            seed = BASE_SEED + (sum(ord(ch) for ch in cid) % 100) * 1000 + i
            t0 = time.time()
            print(f"[DATA] {cid} var{i:02d} seed={seed}", flush=True)
            with torch.no_grad():
                img = pipe(
                    prompt_embeds=c1, pooled_prompt_embeds=p1,
                    negative_prompt_embeds=nc1, negative_pooled_prompt_embeds=np1,
                    ip_adapter_image=ref_img,
                    width=IMAGE_SIZE, height=IMAGE_SIZE,
                    num_inference_steps=NUM_STEPS, guidance_scale=GUIDANCE_SCALE,
                    generator=torch.Generator(device="cuda").manual_seed(seed),
                ).images[0]
            img.save(out, format="PNG")
            apply_manga_monochrome(out, black_point=0, white_point=216, gamma=0.80, keep_raw=False)
            caption = f"{trigger}, {appearance}, {scene_short}"
            (train_dir / f"var{i:02d}.txt").write_text(caption + "\n", encoding="utf-8")
            print(f"  saved {out.name} ({time.time()-t0:.1f}s, elapsed {(time.time()-t_all)/60:.1f} min)", flush=True)
    print("DATASET_DONE", flush=True)


main()
