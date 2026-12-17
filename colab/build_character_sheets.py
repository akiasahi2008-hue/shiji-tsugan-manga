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
STYLE_REF_SCALE_FEMALE = 0.45

# 時代別の画風参照（周紀=巻1、秦紀=巻6、漢紀=巻10。内容は巻1〜5で共通、巻6以降で共通）
STYLE_REF_PATHS = {
    "周": MANGA_ROOT / "works" / "vol01" / "style_ref.png",
    "秦": MANGA_ROOT / "works" / "vol06" / "style_ref.png",
    "漢": MANGA_ROOT / "works" / "vol10" / "style_ref.png",
    "宋": MANGA_ROOT / "works" / "vol06" / "style_ref.png",
}
STYLE_REF_BY_ERA = {k: Image.open(v).convert("RGB") for k, v in STYLE_REF_PATHS.items()}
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
    if head == "1girl":
        # 女性はアニメ顔・複数人被りを避けるため、style_ref の単一人物（右側の人物）を切り出して参照し、
        # 劇画・青年誌風の顔立ちと太いインク線を明示する。女性用の繊細顔タグは使わない。
        from style_presets import STYLE_COMPEL_PREFIX, STYLE_COMPEL_SUFFIX_BASE, STYLE_NEGATIVE_BASE
        if cid == "lv_hou":
            age_lock = "(mature middle-aged Han Chinese woman around forty-five:1.4), (subtle fine age lines:1.2), (sharp narrow eyes:1.3), (heavy eyebrows:1.25), (stern severe expression:1.35), (firm angular jaw:1.25)"
            extra_age_neg = ", (young woman)1.4, (youthful face)1.45, (teenager)1.55, (child)1.5, (babysh face)1.4"
        elif cid == "yu_ji":
            age_lock = "(tragic beautiful adult Han Chinese woman around thirty:1.35), (sorrowful sharp eyes:1.3), (refined mature angular face:1.3), (elegant stern expression:1.25)"
            extra_age_neg = ", (teenager)1.55, (child)1.5, (schoolgirl)1.5, (young girl)1.5"
        elif cid == "dou_taihou":
            age_lock = "(elderly Han Chinese woman around seventy:1.45), (weathered aged face:1.35), (deep fine age lines:1.35), (sunken stern sharp eyes:1.3), (heavy grey eyebrows:1.25), (dignified severe expression:1.35), (grey hair in high bun with jade hairpins:1.35)"
            extra_age_neg = ", (young woman)1.5, (youthful face)1.55, (smooth skin)1.4, (bangs)1.4, (black hair)1.35, (teenager)1.55, (child)1.5, (schoolgirl)1.5, (young girl)1.5"
        else:
            age_lock = "(mature adult woman:1.3), (sharp defined facial features:1.25), (calm stern eyes:1.2)"
            extra_age_neg = ", (teenager)1.5, (child)1.5, (young girl)1.5"
        rest = (
            f"{age_lock}, {appearance}, single character, solo, alone, one woman only, no other people, "
            "bust portrait, head and shoulders visible, full head and hair bun in frame, looking at viewer, "
            "centered composition, plain white background, bust portrait with hands out of frame, hands out of frame, "
            "ancient Chinese historical gekiga, Han dynasty, harsh black ink brush lineart"
        )
        full_prompt = (
            f"1woman, (monochrome)1.3, (greyscale)1.25, (gekiga:1.6), (seinen manga:1.5), "
            f"(1980s historical manga:1.45), (realistic facial proportions:1.4), (harsh black ink lineart:1.45), "
            f"(heavy ink shading:1.35), (detailed folds:1.3), {rest}, "
            f"(sharp angular mature face:1.35), {STYLE_COMPEL_SUFFIX_BASE}"
        )
        negative = ", ".join([
            STYLE_NEGATIVE_BASE,
            "(anime)1.8, (bishoujo)1.85, (shoujo)1.8, (manga girl)1.75, (big eyes)1.8, (cute)1.8, "
            "(moe)1.8, (kawaii)1.8, (young girl)1.7, (teenager)1.65, (child)1.6, (glossy hair)1.6, "
            "(long eyelashes)1.6, (modern anime)1.8, (pretty face)1.45, (delicate face)1.55, (round face)1.55, "
            "(small nose)1.3, (blush)1.5, (school uniform)1.5" + extra_age_neg,
            "(1boy)1.75, (2boys)1.75, (man)1.7, (male)1.7, (old man)1.65, (two people)1.75, (couple)1.65, "
            "(extra person)1.7, (background character)1.7, (crowd)1.7, (multiple people)1.7, "
            "(weapon)1.5, (sword)1.55, (staff)1.5, (stick)1.5, (fist)1.45, (raised arm)1.45, (pointing)1.45",
            ERA_NEGATIVE,
            META_NEG,
        ])
        return {"prompts": {"full_prompt": full_prompt, "negative": negative}, "head": head, "tags": tags}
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
        era = str(info.get("era", "周"))
        style_ref_img = STYLE_REF_BY_ERA.get(era, STYLE_REF_BY_ERA["周"])
        if not male:
            # 複数人物の構図・男性顔を避けるため、右側の単一人物だけを切り出して参照
            sw, sh = style_ref_img.size
            style_ref_img = style_ref_img.crop((int(sw * 0.26), 0, sw, sh))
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
        print(f"[SHEET] {cid} ({info.get('name', '')}) era={era} ip={ip_scale} seed={seed}", flush=True)
        with torch.no_grad():
            img = pipe(
                prompt_embeds=c1,
                pooled_prompt_embeds=p1,
                negative_prompt_embeds=nc1,
                negative_pooled_prompt_embeds=np1,
                ip_adapter_image=style_ref_img,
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
