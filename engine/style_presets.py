"""横山光輝ふう昭和歴史劇画・白黒ペン画スタイルのプロンプト構築と画像後処理。"""

from __future__ import annotations

import re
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

# ===== プロンプト長の上限（150トークン設定） =====
# SDXL / Animagine XL の CLIP テキストエンコーダは 1 リクエスト 77 トークン
# （うち内容 75 トークン + BOS/EOS）。ComfyUI/A1111 の「75→150 トークン拡張」と同じく、
# Compel の truncate_long_prompts=False（チャンク分割）で 77 トークン×2 チャンク =
# 内容 150 トークンまでを 1 プロンプトの上限として運用する。
# 155 トークン以上（3 チャンク目以降）はモデルの学習時分布から外れ、後半の情景指定が
# 薄まるため、build_panel_prompt に tokenizers を渡すと末尾タグを切り詰めて 150 以内に収める。
PROMPT_TOKEN_BUDGET = 150

# 150 トークン予算用の圧縮ベースネガティブ（重要な項目だけを残した短縮版・77トークン）
STYLE_NEGATIVE_COMPACT = (
    "worst quality, low quality, (color)1.25, (3d)1.2, chibi, cute, moe, cartoon, "
    "big eyes, child, open mouth, flat color, same face, clones, smudge, noise, "
    "(speech bubble)1.4, (text)1.4, (kanji)1.4, watermark, panel border, "
    "(manga page)1.35, (open book)1.35, (split panel)1.35, (framed portrait)1.3, signature, "
    "modern clothes, glasses, blurry, bad hands"
)

_COMPEL_EMPH_RE = re.compile(r"\(([^()]*)\)\s*[0-9.]+")
_COMPEL_PAREN_RE = re.compile(r"\(([^()]*)\)")
_COMPEL_BRACKET_RE = re.compile(r"\[([^()\[\]]*)\]")


def strip_compel_weights(text: str) -> str:
    """Compel が CLIP に渡すテキスト（重み記法の括弧・数値を除去したもの）を返す。"""
    prev = None
    while prev != text:
        prev = text
        text = _COMPEL_EMPH_RE.sub(r"\1", text)
        text = _COMPEL_PAREN_RE.sub(r"\1", text)
        text = _COMPEL_BRACKET_RE.sub(r"\1", text)
    return text


def count_clip_tokens(text: str, tokenizers: Any) -> int:
    """Compel が実際にエンコードする内容トークン数（BOS/EOS を除く、両トークナイザの最大値）。"""
    plain = strip_compel_weights(text or "")
    if not plain:
        return 0
    if not isinstance(tokenizers, (list, tuple)):
        tokenizers = [tokenizers]
    best = 0
    for tk in tokenizers:
        ids = tk(plain, truncation=False)["input_ids"]
        # BatchEncoding / list のどちらでも先頭シーケンスの長さを取る
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        n = len(ids) - 2
        if n > best:
            best = n
    return max(0, best)


def _split_top_level_commas(text: str) -> List[str]:
    """括弧の内側のカンマを無視してトップレベルでタグ列を分割する。"""
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            piece = "".join(buf).strip()
            if piece:
                parts.append(piece)
            buf = []
        else:
            buf.append(ch)
    piece = "".join(buf).strip()
    if piece:
        parts.append(piece)
    return parts


def trim_to_token_budget(text: str, tokenizers: Any, max_tokens: int) -> str:
    """カンマ区切りのタグ列を末尾から落として max_tokens 以内に収める。"""
    if not text or max_tokens <= 0:
        return ""
    if count_clip_tokens(text, tokenizers) <= max_tokens:
        return text
    parts = _split_top_level_commas(text)
    while len(parts) > 1:
        parts.pop()
        cand = ", ".join(parts)
        if count_clip_tokens(cand, tokenizers) <= max_tokens:
            return cand
    return ""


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


def _build_negative_parts(sdxl_tags: str, is_solo: bool, is_female_only: bool,
                          era_neg: str, panel_neg: str) -> List[str]:
    """人数・時代・パネル固有のネガティブ断片を優先順に返す。"""
    parts: List[str] = []
    if "no humans" in sdxl_tags:
        parts.append(NEG_EXTRA_SCENERY)
    else:
        parts.append(NEG_EXTRA_FEMALE if is_female_only else NEG_EXTRA_MALE_ANTI_GIRL)
        if "3boys" in sdxl_tags:
            parts.append(NEG_EXTRA_TRIO)
        elif "2boys" in sdxl_tags:
            parts.append(NEG_EXTRA_DUO)
        elif is_solo:
            parts.append(NEG_EXTRA_SOLO)
    if era_neg:
        parts.append(era_neg)
    if panel_neg:
        parts.append(panel_neg)
    return parts


def build_panel_prompt(script: Dict[str, Any], panel: Dict[str, Any],
                       tokenizers: Any = None, max_tokens: Optional[int] = None) -> Dict[str, str]:
    """NoobAI / Animagine / Juggernaut-Img2Img 向けのプロンプトを組み立てる。

    tokenizers（HF の CLIP トークナイザ 1 つまたはリスト）と max_tokens（例: 150）を渡すと、
    Compel が実際にエンコードする内容トークン数が max_tokens 以内に収まるよう、
    positive は情景タグ列の末尾を、negative は圧縮ベース＋優先順位で切り詰める。
    """
    sdxl_tags = str(panel.get("sdxl_tags", "")).strip()

    neg_extra = [STYLE_NEGATIVE_BASE]
    is_solo = (
        ("1boy" in sdxl_tags or "1girl" in sdxl_tags)
        and "crowd" not in sdxl_tags
        and "attendants" not in sdxl_tags
    )
    is_female_only = "1girl" in sdxl_tags and "1boy" not in sdxl_tags and "2boys" not in sdxl_tags
    era_neg = str(script.get("era_negative", "")).strip()
    panel_neg = str(panel.get("neg_extra", "")).strip()
    neg_extra.extend(_build_negative_parts(sdxl_tags, is_solo, is_female_only, era_neg, panel_neg))
    negative = ", ".join(neg_extra)

    budget_mode = tokenizers is not None and bool(max_tokens)
    if budget_mode:
        # 150 トークン（2 チャンク）予算: 圧縮ベース → 人数系 → era_negative（先頭優先）→ パネル固有
        core_parts = [STYLE_NEGATIVE_COMPACT]
        if "no humans" in sdxl_tags:
            core_parts.append(NEG_EXTRA_SCENERY)
        else:
            core_parts.append(NEG_EXTRA_FEMALE if is_female_only else NEG_EXTRA_MALE_ANTI_GIRL)
            if "3boys" in sdxl_tags:
                core_parts.append(NEG_EXTRA_TRIO)
            elif "2boys" in sdxl_tags:
                core_parts.append(NEG_EXTRA_DUO)
            elif is_solo:
                core_parts.append(NEG_EXTRA_SOLO)
        core = ", ".join(core_parts)
        core_n = count_clip_tokens(core, tokenizers)
        remaining = max(0, int(max_tokens) - core_n)
        panel_n = count_clip_tokens(panel_neg, tokenizers) if panel_neg else 0
        # パネル固有ネガ（吹き出し・テキスト等）を最低限残し、残りを era_negative の先頭優先で使う
        panel_reserve = min(panel_n, 15)
        era_kept = trim_to_token_budget(era_neg, tokenizers, max(0, remaining - panel_reserve)) if era_neg else ""
        used = core_n
        if era_kept:
            used = count_clip_tokens(f"{core}, {era_kept}", tokenizers)
        panel_kept = trim_to_token_budget(panel_neg, tokenizers, max(0, int(max_tokens) - used)) if panel_neg else ""
        negative = ", ".join(p for p in (core, era_kept, panel_kept) if p)
        # 境界トークンの差分を吸収して確実に上限内へ
        while count_clip_tokens(negative, tokenizers) > int(max_tokens):
            if panel_kept:
                panel_kept = trim_to_token_budget(panel_kept, tokenizers, max(0, count_clip_tokens(panel_kept, tokenizers) - 4))
            elif era_kept:
                era_kept = trim_to_token_budget(era_kept, tokenizers, max(0, count_clip_tokens(era_kept, tokenizers) - 4))
            else:
                break
            negative = ", ".join(p for p in (core, era_kept, panel_kept) if p)

    if sdxl_tags:
        has_humans = "no humans" not in sdxl_tags
        detail_tag = "intricate armor" if "armor" in sdxl_tags else "intricate fabric patterns"
        count_head, rest_tags = _split_count_prefix(sdxl_tags)
        if is_solo and count_head and "solo" not in count_head.lower():
            count_head = f"{count_head}, solo"

        pass2_head = f"{count_head}, " if count_head else ""
        if has_humans:
            if is_female_only:
                if "old woman" in sdxl_tags or "elderly" in sdxl_tags:
                    face_block = "deeply wrinkled aged face, weathered lines, sunken stern eyes, gray white hair"
                else:
                    face_block = STYLE_COMPEL_FEMALE_TAGS
            else:
                face_block = STYLE_COMPEL_FACE_TAGS
        else:
            face_block = ""

        def _compose_positive(scene_tags: str) -> str:
            if count_head and scene_tags:
                lead = f"{count_head}, {STYLE_COMPEL_PREFIX}, {scene_tags}"
            elif count_head:
                lead = f"{count_head}, {STYLE_COMPEL_PREFIX}"
            else:
                lead = f"{STYLE_COMPEL_PREFIX}, {scene_tags}" if scene_tags else STYLE_COMPEL_PREFIX
            if has_humans:
                return f"{lead}, {face_block}, {detail_tag}, {STYLE_COMPEL_SUFFIX_BASE}"
            return f"{lead}, {STYLE_COMPEL_SUFFIX_BASE}"

        full_prompt = _compose_positive(rest_tags)
        if budget_mode and count_clip_tokens(full_prompt, tokenizers) > int(max_tokens):
            # 人数タグ・画風タグ・顔タグを残し、情景タグ列（rest_tags）の末尾から落とす
            scene_parts = _split_top_level_commas(rest_tags)
            while len(scene_parts) > 1 and count_clip_tokens(full_prompt, tokenizers) > int(max_tokens):
                scene_parts.pop()
                full_prompt = _compose_positive(", ".join(scene_parts))
            rest_tags = ", ".join(scene_parts)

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
