"""Qwen-Image 2.1 用の自然言語プロンプト構築・キャラクター識別カード・解像度選択。"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

MANGA_ROOT = Path(__file__).resolve().parent.parent
IDENTITIES_PATH = MANGA_ROOT / "characters" / "character_identities.json"

# 昭和歴史劇画（横山光輝風）を狙った白黒インク＋スクリーントーンの画風指示。
QWEN_STYLE_PANEL = (
    "A single monochrome black-and-white Japanese historical gekiga manga panel drawn in 1980s ink-and-screentone style: "
    "bold black brush-ink outlines, strong solid black shadows and hair, bold black shapes, fine hatching, coarse dot screentone shading, "
    "crisp white paper, high contrast, dramatic cinematic composition, ancient China setting, richly detailed background filling the frame. "
    "Fill the whole canvas with ONE continuous artwork: no panel border, no frame, no text, no letters, no speech bubbles, "
    "no sound effects, no watermark, not a character reference sheet, not a collage."
)

QWEN_STYLE_SHEET = (
    "Monochrome black-and-white 1980s gekiga manga character reference portrait: bold black brush-ink outlines, "
    "solid black shadows, fine hatching and dot screentone, crisp white paper. Single person only, head and shoulders bust, "
    "centered on a plain white background with a few rough ink strokes. No text, no letters, no labels, no border, "
    "no speech bubbles, no watermark, not a collage, not multiple views."
)

_WEIGHT_RE = re.compile(r"\(([^()]*)\)\s*[0-9.]+")
_PAREN_RE = re.compile(r"\(([^()]*)\)")

_BOORU_DROP = {
    "1boy", "2boys", "3boys", "4boys", "5boys", "6+boys", "multiple boys",
    "1girl", "2girls", "3girls", "multiple girls", "solo", "duo", "trio",
    "no humans", "scenery", "monochrome", "greyscale", "manga", "gekiga",
    "seinen", "retro artstyle", "retro 1980s style", "black ink lineart",
    "masterpiece", "best quality", "high contrast ink", "dramatic shading",
    "detailed folds", "white background", "clean white background",
}


def load_identities(path: Optional[Path] = None) -> Dict[str, Dict[str, str]]:
    p = Path(path) if path else IDENTITIES_PATH
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def get_identity(char_id: str, script: Dict[str, Any], identities: Dict[str, Dict[str, str]]) -> Dict[str, str]:
    """識別カード → script.json の cast 情報の順にフォールバックしてキャラ情報を返す。"""
    card = identities.get(char_id)
    cast = script.get("cast", {}).get(char_id, {}) or {}
    name_ja = (card or {}).get("name_ja") or cast.get("name", char_id)
    name_en = (card or {}).get("name_en") or char_id.replace("_", " ")
    identity_en = (card or {}).get("identity_en") or cast.get("appearance_en", "")
    return {"name_ja": name_ja, "name_en": name_en, "identity_en": identity_en}


def _position_labels(n: int) -> List[str]:
    if n <= 0:
        return []
    if n == 1:
        return ["in the center"]
    if n == 2:
        return ["on the left", "on the right"]
    if n == 3:
        return ["on the left", "in the center", "on the right"]
    if n == 4:
        return ["on the far left", "on the left", "on the right", "on the far right"]
    return [f"number {i + 1} from the left" for i in range(n)]


def clean_sdxl_tags(tags: str) -> str:
    """Danbooru タグ列から人数・画風タグを除き、情景記述として使える形に整える。"""
    if not tags:
        return ""
    text = _WEIGHT_RE.sub(r"\1", tags)
    text = _PAREN_RE.sub(r"\1", text)
    parts: List[str] = []
    for raw in text.split(","):
        piece = raw.strip().strip("()[]")
        if not piece:
            continue
        if piece.lower() in _BOORU_DROP:
            continue
        if re.fullmatch(r"[0-9.]+", piece):
            continue
        parts.append(piece)
    return ", ".join(parts)


def build_sheet_prompt(char_id: str, script: Dict[str, Any], identities: Dict[str, Dict[str, str]]) -> str:
    info = get_identity(char_id, script, identities)
    return (
        f"Character reference portrait of {info['name_en']} ({info['name_ja']}): {info['identity_en']}. "
        "Look toward the viewer with a calm neutral expression. " + QWEN_STYLE_SHEET
    )


def resolve_sheet_path(char_id: str, root: Optional[Path] = None) -> Optional[Path]:
    """Qwen 用シートを優先し、無ければ既存 sheet.png を返す。"""
    base = Path(root) if root else MANGA_ROOT
    for name in ("sheet_qwen.png", "sheet.png"):
        p = base / "characters" / char_id / name
        if p.exists():
            return p
    return None


def ref_ids_for_panel(panel: Dict[str, Any], root: Optional[Path] = None) -> List[str]:
    refs: List[str] = []
    for cid in panel.get("characters", []) or []:
        if cid in refs:
            continue
        if resolve_sheet_path(cid, root) is not None:
            refs.append(cid)
    return refs[:10]


def build_scene_text(panel: Dict[str, Any], prompt_entry: Optional[Dict[str, Any]] = None) -> str:
    """手書きの自然言語シーン（qwen_prompts.json）を優先し、無ければ既存フィールドから合成する。"""
    if prompt_entry and prompt_entry.get("scene_en"):
        return str(prompt_entry["scene_en"]).strip()
    shot = str(panel.get("shot_en", "")).strip().rstrip(".")
    main = str(panel.get("prompt_en", "")).strip().rstrip(".")
    extra = clean_sdxl_tags(str(panel.get("sdxl_tags", "")))
    bits = [b for b in (shot, main, extra) if b]
    return ". ".join(bits)


def build_panel_prompt(
    script: Dict[str, Any],
    panel: Dict[str, Any],
    identities: Optional[Dict[str, Dict[str, str]]] = None,
    prompt_entry: Optional[Dict[str, Any]] = None,
    available_sheets: Optional[Sequence[str]] = None,
    include_style: bool = True,
) -> Dict[str, Any]:
    """Qwen-Image 2.1 の 1 コマ用プロンプトと参照キャラ ID リストを返す。

    prompt_entry (works/volNN/qwen_prompts.json の 1 コマ分) があれば scene_en を優先。
    available_sheets を渡すとその ID の中からだけ参照画像を選ぶ（Colab 実行時の実在チェック用）。
    """
    id_map = identities if identities is not None else load_identities()
    scene = build_scene_text(panel, prompt_entry)
    chars: List[str] = list(panel.get("characters", []) or [])
    if available_sheets is not None:
        avail = set(available_sheets)
    else:
        avail = {cid for cid in chars if resolve_sheet_path(cid) is not None}
    ref_ids = [cid for cid in chars if cid in avail]
    # 参照は重複排除・最大10枚
    seen = set()
    ref_ids = [c for c in ref_ids if not (c in seen or seen.add(c))][:10]
    ref_pos = {cid: i + 1 for i, cid in enumerate(ref_ids)}

    blocks: List[str] = []
    if scene:
        blocks.append(scene)
    labels = _position_labels(len(chars))
    char_lines: List[str] = []
    for cid, pos in zip(chars, labels):
        info = get_identity(cid, script, id_map)
        if cid in ref_pos:
            char_lines.append(
                f"Reference image {ref_pos[cid]} shows {info['name_en']} ({info['name_ja']}): {info['identity_en']}. "
                f"Draw {info['name_en']} {pos}, keeping his face and costume from his reference image."
            )
        else:
            char_lines.append(
                f"{info['name_en']} ({info['name_ja']}) {pos}: {info['identity_en']}."
            )
    if char_lines:
        blocks.append(" ".join(char_lines))
        blocks.append(
            "All named characters must look clearly different in age, face shape and facial hair; never reuse the same face. "
            "Any background people (attendants, soldiers, townsfolk) should also have varied ordinary faces, never identical clones."
        )
    else:
        blocks.append("No named characters in this shot. If people appear in the distance, draw them as varied small background figures.")
    if include_style:
        blocks.append(QWEN_STYLE_PANEL)
    return {
        "prompt": "\n".join(blocks),
        "ref_ids": ref_ids,
        "ref_images": [str(resolve_sheet_path(c)) for c in ref_ids],
    }


def pick_qwen_size(rect_w: int, rect_h: int, target_pixels: int = 1100000) -> Tuple[int, int]:
    """コマの縦横比を保ち、約 target_pixels 画素・16 の倍数の (width, height) を返す。"""
    ratio = rect_w / rect_h
    h = math.sqrt(target_pixels / ratio)
    w = h * ratio
    w16 = max(512, int(round(w / 16)) * 16)
    h16 = max(512, int(round(h / 16)) * 16)
    # 極端な縦横比でも上限を抑える
    if w16 > 1792:
        w16 = 1792
        h16 = max(512, int(round((w16 / ratio) / 16)) * 16)
    if h16 > 1792:
        h16 = 1792
        w16 = max(512, int(round((h16 * ratio) / 16)) * 16)
    return w16, h16
