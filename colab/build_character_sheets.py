# -*- coding: utf-8 -*-
"""主要人物の共通参照画像（characters/<id>/sheet.png）を一括生成する。

使い方（Google Colab）:
  1. generate_panels_sdxl.ipynb の Cell 1〜4 を実行して pipe を準備
  2. このファイルを実行: exec(open('.../colab/build_character_sheets.py', encoding='utf-8').read(), globals())
     - 既存の sheet.png はスキップ
     - 個別に作り直す場合は ONLY = ['liu_bang'] を指定
"""
import json
import time
from pathlib import Path

from PIL import Image
import torch

MANGA_ROOT = Path(globals().get("MANGA_ROOT", "/content/drive/MyDrive/史書/資治通鑑/manga"))
ENGINE_DIR = Path(globals().get("ENGINE_DIR", MANGA_ROOT / "engine"))
import sys
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from style_presets import build_panel_prompt, apply_manga_monochrome

# === 設定 ===
ONLY = list(globals().get("CHARACTER_SHEET_ONLY_OVERRIDE", []))  # 例: ['liu_bang'] / [] なら main 全員の未生成分
FORCE = bool(globals().get("CHARACTER_SHEET_FORCE_OVERRIDE", False))  # True: 既存 sheet.png も上書き
SHEET_SIZE = 1024    # 正方形。顔と冠・肩・胸元が均等に見える参照ポートレート
NUM_STEPS = 28
GUIDANCE_SCALE = 6.5
BASE_SEED = 760000
STYLE_REF_SCALE_MALE = 0.45
STYLE_REF_SCALE_FEMALE = 0.15

STYLE_REF_PATH = MANGA_ROOT / "works" / "vol10" / "style_ref.png"
STYLE_REF_IMG = Image.open(STYLE_REF_PATH).convert("RGB")
REGISTRY_PATH = MANGA_ROOT / "characters" / "registry.json"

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
    "(framed portrait)1.6, (horizontal divider)1.6, (border)1.5, "
    "(watermark)1.4, (signature)1.4, (background scenery)1.25, "
    "(turban)1.55, (headband)1.45, (bandana)1.55, (loincloth)1.5, (toga)1.5, "
    "(bare shoulders)1.35, (sleeveless shirt)1.35, (simple white tunic)1.3, "
    "(european crown)1.6, (spiky crown)1.6, (tiara)1.55, (sunburst crown)1.55, "
    "(two characters)1.6, (duplicate)1.6, (cropped head)1.6, (cut off head)1.6, (close-up)1.2, (frame)1.5"
)

FEMALE_WORDS = ("woman", "empress", "queen", "princess", "girl", "noblewoman", "beauty", "consort", "dowager", "lady")


def is_female(appearance: str) -> bool:
    low = appearance.lower()
    return any(w in low for w in FEMALE_WORDS)


def build_sheet_prompt(cid: str, info: dict) -> dict:
    appearance = str(info.get("appearance_en", cid)).strip()
    costume = str(info.get("costume_lock_en", "")).strip()
    if costume and costume.lower() not in appearance.lower():
        appearance = f"{appearance}, {costume}"
    head = "1girl" if is_female(appearance) else "1boy"
    tags = (
        f"{head}, {appearance}, single character, solo, bust portrait, head and shoulders visible, "
        "full head and headwear in frame, looking at viewer, neutral calm expression, centered composition, "
        "plain white background, ancient Chinese historical manga, Han dynasty, clean ink lineart"
    )
    script = {"era_negative": ERA_NEGATIVE, "cast": {}}
    panel = {"sdxl_tags": tags, "neg_extra": META_NEG}
    prompts = build_panel_prompt(script, panel)
    return {"prompts": prompts, "head": head, "tags": tags}


def main():
    # フルGPUへ移動（すでに移動済みでも安全）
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

    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    targets = []
    for cid, info in registry.items():
        if ONLY:
            if cid not in ONLY:
                continue
        else:
            if not info.get("main"):
                continue
        sheet_path = MANGA_ROOT / info.get("sheet", f"characters/{cid}/sheet.png")
        if sheet_path.exists() and not FORCE and cid not in ONLY:
            print(f"[SKIP] {cid} {sheet_path.name}", flush=True)
            continue
        targets.append((cid, info, sheet_path))

    print(f"SHEET_TARGETS {len(targets)} -> {MANGA_ROOT / 'characters'}", flush=True)
    t_all = time.time()
    generated = 0
    for idx, (cid, info, sheet_path) in enumerate(targets):
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        built = build_sheet_prompt(cid, info)
        prompts = built["prompts"]
        head = built["head"]
        male = head == "1boy"
        ip_scale = STYLE_REF_SCALE_MALE if male else STYLE_REF_SCALE_FEMALE
        pipe.set_ip_adapter_scale(ip_scale)
        c1, p1 = compel_long(prompts["full_prompt"])
        nc1, np1 = compel_long(prompts["negative"])
        max_len = max(c1.shape[1], nc1.shape[1])
        if c1.shape[1] < max_len:
            c1 = torch.nn.functional.pad(c1, (0, 0, 0, max_len - c1.shape[1]))
        if nc1.shape[1] < max_len:
            nc1 = torch.nn.functional.pad(nc1, (0, 0, 0, max_len - nc1.shape[1]))
        seed = BASE_SEED + idx * 100 + sum(ord(ch) for ch in cid) % 100
        t0 = time.time()
        print(f"[SHEET] {cid} ({info.get('name', '')}) ip={ip_scale} seed={seed}", flush=True)
        with torch.no_grad():
            img = pipe(
                prompt_embeds=c1,
                pooled_prompt_embeds=p1,
                negative_prompt_embeds=nc1,
                negative_pooled_prompt_embeds=np1,
                ip_adapter_image=STYLE_REF_IMG,
                width=SHEET_SIZE,
                height=SHEET_SIZE,
                num_inference_steps=NUM_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=torch.Generator(device="cuda").manual_seed(seed),
            ).images[0]
        img.save(sheet_path, format="PNG")
        apply_manga_monochrome(sheet_path, black_point=0, white_point=216, gamma=0.80, keep_raw=False)
        (sheet_path.parent / "sheet_prompt.txt").write_text(
            f"trigger: {info.get('trigger', '')}\n\nPOSITIVE:\n{prompts['full_prompt']}\n\nNEGATIVE:\n{prompts['negative']}\n",
            encoding="utf-8",
        )
        generated += 1
        print(f"  -> saved {sheet_path} ({time.time()-t0:.1f}s, {generated}/{len(targets)}, elapsed {(time.time()-t_all)/60:.1f} min)", flush=True)
    print(f"CHARACTER_SHEETS_DONE generated={generated} elapsed={(time.time()-t_all)/60:.1f} min", flush=True)


main()
