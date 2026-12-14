"""横山光輝ふう昭和歴史劇画・白黒ペン画スタイルのプロンプト構築と画像後処理。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageFilter, ImageOps

STYLE_SHORT_GEKIGA = "monochrome, greyscale, manga, ink, gekiga, fine lineart, white background"

STYLE_GEKIGA = (
    "gekiga, seinen, retro artstyle, monochrome, greyscale, manga, "
    "traditional media, ink, detailed folds, dramatic shading, "
    "ink lines, clean white background, masterpiece, best quality"
)

# NoobAI-XL / Animagine-XL 向け（格子暴走する crosshatching や過剰重み1.4、白飛びの原因を除外し、モノクロ・漫画指定を先頭チャンクに配置）
STYLE_COMPEL_PREFIX = (
    "(monochrome)1.25, (greyscale)1.2, (manga)1.25, (gekiga)1.25, (seinen)1.25, "
    "(retro 1980s style)1.2, retro artstyle, black ink lineart"
)

STYLE_COMPEL_FACE_TAGS = (
    "(realistic)1.15, sharp facial features, detailed face, heavy eyebrows, "
    "stern expression, stoic, angular jaw, deep-set eyes"
)

STYLE_COMPEL_SUFFIX_BASE = (
    "detailed folds, dramatic shading, high contrast ink, masterpiece, best quality"
)

# 2パス目 (Juggernaut-XL Img2Img) 用：細線・暗部明暗の劇画変換
STYLE_PASS2_GEKIGA = (
    "pure monochrome Japanese historical manga, ultra-fine ink pen linework, "
    "delicate thin lines, fine parallel hatching inside dark folds, "
    "subtle tonal variation in dark cloaks and robes, crisp black and white ink"
)

STYLE_COMPEL_FEMALE_TAGS = (
    "delicate feminine face, graceful ancient chinese woman, expressive sad eyes, "
    "fine hair strands, slender neck"
)

# 白紙化・セピア霧化の原因となる comic, soft lines, simple background, heavy outlines, solid black fills, cel shading を除外
STYLE_NEGATIVE_BASE = (
    "worst quality, low quality, (color)1.25, (3d)1.2, "
    "chibi, cute, moe, kawaii, cartoon, modern anime, webtoon, "
    "big eyes, wide-eyed, round face, child, shota, young boy, open mouth, surprised, blush, "
    "comical face, dot eyes, bishounen, pretty boy, flat color, "
    "same face, identical faces, clones, twins, lookalikes, repetitive faces, "
    "smudge, noise, grain, (speech bubble)1.4, (dialogue box)1.4, (text)1.4, (kanji)1.4, (japanese text)1.4, "
    "watermark, panel border, comic page, inset panel, "
    "(comic book)1.35, (manga page)1.35, (open book)1.35, (magazine)1.35, (reading)1.3, "
    "(split panel)1.35, (comic panels)1.35, (2koma)1.35, (horizontal divider)1.35, (framed portrait)1.3, "
    "earring, beret, military salute, robot, mecha, spider, signature, stamp box, "
    "modern clothes, glasses, spectacles, eyewear, hat brim, cowboy hat, oni, horns, mask, samurai, "
    "angel wings, feathered hat, blurry, bad hands"
)

STYLE_POSITIVE = STYLE_GEKIGA
STYLE_NEGATIVE = STYLE_NEGATIVE_BASE
NEG_EXTRA_MALE_ANTI_GIRL = "anime girl"
NEG_EXTRA_FEMALE = (
    "beard, mustache, facial hair, stubble, goatee, masculine jaw, "
    "muscular man, heavy thick eyebrows, 1boy, man"
)

NEG_EXTRA_SOLO = (
    "2boys, 3boys, 4boys, 6+boys, multiple boys, 2girls, 3girls, multiple girls, duo, trio, crowd, "
    "extra people, extra person, 2 people, second rider"
)
NEG_EXTRA_DUO = "3boys, 4boys, 6+boys, 5boys, crowd, extra people, 3 people"
NEG_EXTRA_TRIO = (
    "4boys, 5boys, 6+boys, multiple boys, crowd, extra people, extra person, "
    "4 people, group of four, background characters, servant, comical face"
)
NEG_EXTRA_SCENERY = (
    "person, people, human, humans, man, men, boy, boys, girl, crowd, "
    "silhouette, shadow figure, statue, warrior, soldier, armor, helmet, hood, kneeling, "
    "humanoid, anthro, furry, standing upright, muscular human torso, portrait, face, "
    "1boy, 1girl, 2boys, multiple boys"
)

_COUNT_PREFIXES = (
    "multiple boys",
    "no humans",
    "3boys",
    "2boys",
    "1boy",
    "1girl",
)


def _split_count_prefix(tags: str) -> tuple[str, str]:
    """Animagine/NoobAI向けに人数・無人タグを先頭へ分離する。"""
    parts = [p.strip() for p in tags.split(",") if p.strip()]
    count_parts: List[str] = []
    rest_parts: List[str] = []
    for i, part in enumerate(parts):
        low = part.lower()
        if i <= 2 and (low in _COUNT_PREFIXES or low in ("trio", "duo")):
            count_parts.append(part)
        else:
            rest_parts.append(part)
    return ", ".join(count_parts), ", ".join(rest_parts)


def _short_char_traits(appearance_en: str, max_parts: int = 3) -> str:
    parts = [p.strip() for p in appearance_en.split(",") if p.strip()]
    return ", ".join(parts[:max_parts])


def build_panel_prompt(script: Dict[str, Any], panel: Dict[str, Any]) -> Dict[str, str]:
    """NoobAI / Animagine / Juggernaut-Img2Img 向けのプロンプトを組み立てる。"""
    sdxl_tags = str(panel.get("sdxl_tags", "")).strip()

    neg_parts = [STYLE_NEGATIVE_BASE]
    is_solo = (
        ("1boy" in sdxl_tags or "1girl" in sdxl_tags)
        and "crowd" not in sdxl_tags
        and "attendants" not in sdxl_tags
    )
    is_female_only = "1girl" in sdxl_tags and "1boy" not in sdxl_tags and "2boys" not in sdxl_tags
    if "no humans" in sdxl_tags:
        neg_parts.append(NEG_EXTRA_SCENERY)
    else:
        if is_female_only:
            neg_parts.append(NEG_EXTRA_FEMALE)
        else:
            neg_parts.append(NEG_EXTRA_MALE_ANTI_GIRL)
        if "3boys" in sdxl_tags:
            neg_parts.append(NEG_EXTRA_TRIO)
        elif "2boys" in sdxl_tags:
            neg_parts.append(NEG_EXTRA_DUO)
        elif is_solo:
            neg_parts.append(NEG_EXTRA_SOLO)
    era_neg = str(script.get("era_negative", "")).strip()
    if era_neg:
        neg_parts.append(era_neg)
    panel_neg = str(panel.get("neg_extra", "")).strip()
    if panel_neg:
        neg_parts.append(panel_neg)
    negative = ", ".join(neg_parts)

    if sdxl_tags:
        has_humans = "no humans" not in sdxl_tags
        detail_tag = "intricate armor" if "armor" in sdxl_tags else "intricate fabric patterns"
        count_head, rest_tags = _split_count_prefix(sdxl_tags)
        if is_solo and count_head and "solo" not in count_head.lower():
            count_head = f"{count_head}, solo"
        if count_head and rest_tags:
            lead_block = f"{count_head}, {STYLE_COMPEL_PREFIX}, {rest_tags}"
        elif count_head:
            lead_block = f"{count_head}, {STYLE_COMPEL_PREFIX}"
        else:
            lead_block = f"{STYLE_COMPEL_PREFIX}, {sdxl_tags}"

        pass2_head = f"{count_head}, " if count_head else ""
        if has_humans:
            if is_female_only:
                if "old woman" in sdxl_tags or "elderly" in sdxl_tags:
                    face_block = "deeply wrinkled aged face, weathered lines, sunken stern eyes, gray white hair"
                else:
                    face_block = STYLE_COMPEL_FEMALE_TAGS
            else:
                face_block = STYLE_COMPEL_FACE_TAGS
            full_prompt = (
                f"{lead_block}, "
                f"{face_block}, {detail_tag}, {STYLE_COMPEL_SUFFIX_BASE}"
            )
            pass2_prompt = f"{pass2_head}{STYLE_PASS2_GEKIGA}"
        else:
            full_prompt = f"{lead_block}, {STYLE_COMPEL_SUFFIX_BASE}"
            pass2_prompt = f"{pass2_head}{STYLE_PASS2_GEKIGA}"
        return {
            "positive": f"{sdxl_tags}, {STYLE_SHORT_GEKIGA}",
            "positive_2": f"{sdxl_tags}, {STYLE_GEKIGA}",
            "full_prompt": full_prompt,
            "lineart_pass2_prompt": pass2_prompt,
            "negative": negative,
        }

    cast_map: Dict[str, Dict[str, Any]] = script.get("cast", {})
    short_char_tags: List[str] = []
    for char_id in panel.get("characters", []):
        char_info = cast_map.get(char_id)
        if char_info and char_info.get("appearance_en"):
            short_char_tags.append(_short_char_traits(char_info["appearance_en"]))

    scene_parts: List[str] = []
    if panel.get("shot_en"):
        scene_parts.append(panel["shot_en"])
    if panel.get("prompt_en"):
        scene_parts.append(panel["prompt_en"])
    if short_char_tags:
        scene_parts.append(", ".join(short_char_tags))
    scene_str = ", ".join(p.strip().rstrip(",") for p in scene_parts if p and p.strip())

    full_prompt = (
        f"{STYLE_COMPEL_PREFIX}, {scene_str}, {STYLE_COMPEL_FACE_TAGS}, {STYLE_COMPEL_SUFFIX_BASE}"
        if scene_str
        else f"{STYLE_COMPEL_PREFIX}, {STYLE_COMPEL_SUFFIX_BASE}"
    )
    pass2_prompt = f"{scene_str}, {STYLE_PASS2_GEKIGA}" if scene_str else STYLE_PASS2_GEKIGA
    return {
        "positive": f"{scene_str}, {STYLE_SHORT_GEKIGA}" if scene_str else STYLE_SHORT_GEKIGA,
        "positive_2": f"{scene_str}, {STYLE_GEKIGA}" if scene_str else STYLE_GEKIGA,
        "full_prompt": full_prompt,
        "lineart_pass2_prompt": pass2_prompt,
        "negative": negative,
    }


def apply_manga_monochrome(
    img_path: str | Path,
    out_path: Optional[str | Path] = None,
    black_point: int = 0,
    white_point: int = 216,
    gamma: float = 0.80,
    keep_raw: bool = True,
) -> Path:
    """グレースケール化し、暗部の明暗(0付近)を一切潰さず白地だけを飛ばして繊細な細線を保つ。"""
    src = Path(img_path)
    dst = Path(out_path) if out_path else src

    with Image.open(src) as im:
        if keep_raw and out_path is None:
            raw_path = src.with_name(src.stem + ".raw.png")
            im.save(raw_path, format="PNG")

        gray = ImageOps.grayscale(im)
        span = max(1, white_point - black_point)
        lut = []
        for v in range(256):
            if v <= black_point:
                lut.append(0)
            elif v >= white_point:
                lut.append(255)
            else:
                x = (v - black_point) / span
                lut.append(int(255 * (x ** gamma)))
        leveled = gray.point(lut)
        sharpened = leveled.filter(ImageFilter.UnsharpMask(radius=0.8, percent=70, threshold=3))
        rgb = sharpened.convert("RGB")
        dst.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dst, format="PNG", optimize=True)

    return dst
