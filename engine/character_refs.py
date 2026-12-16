# -*- coding: utf-8 -*-
"""人物設定画・キャラクターLoRAをコマ生成へ適用するための共通ヘルパー。

- 監視台帳: manga/characters/registry.json
- 人物参照画像: manga/characters/<char_id>/sheet.png
- 人物LoRA: manga/characters/<char_id>/lora.safetensors（任意）

生成スクリプト側は、パネルに登場する人物の中から参照画像がある人物を優先し、
IP-Adapter にその人物の sheet.png を渡す。LoRA が存在する場合は自動でロードし、
対応するトリガートークン（例: zztj_liu_bang）をプロンプト先頭へ付与する。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

DEFAULT_STYLE_IP_SCALE = 0.45
# 人物設定画は構図まで引き寄せるため低め（0.55 だと1人アップの構図に固定されやすい）
DEFAULT_CHAR_IP_SCALE = 0.30
DEFAULT_CHAR_MULTI_SCALE = 0.24
DEFAULT_CHAR_IP_SCALE_LORA = 0.18
DEFAULT_CHAR_MULTI_SCALE_LORA = 0.15
DEFAULT_CHAR_LORA_WEIGHT = 0.60
DEFAULT_FEMALE_IP_SCALE = 0.20

# キャラクターLoRAを一括で無効化したい場合は False に変更（設定画参照のみで生成）
USE_CHARACTER_LORA = True

_LOADED_LORAS: set[str] = set()


def load_registry(manga_root: str | Path) -> Dict[str, Any]:
    path = Path(manga_root) / "characters" / "registry.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(manga_root: str | Path, rel: Optional[str]) -> Optional[Path]:
    if not rel:
        return None
    p = Path(manga_root) / rel
    return p if p.is_file() else None


def get_character_sheet(cid: str, registry: Dict[str, Any], manga_root: str | Path) -> Optional[Path]:
    info = registry.get(cid)
    if not info:
        return None
    return _resolve(manga_root, info.get("sheet"))


def get_character_lora(cid: str, registry: Dict[str, Any], manga_root: str | Path) -> Optional[Path]:
    info = registry.get(cid)
    if not info:
        return None
    return _resolve(manga_root, info.get("lora"))


def panel_character_ids(panel: Dict[str, Any]) -> List[str]:
    seen = []
    for cid in panel.get("characters", []) or []:
        if cid not in seen:
            seen.append(cid)
    return seen


def choose_ip_adapter_input(
    panel: Dict[str, Any],
    registry: Dict[str, Any],
    manga_root: str | Path,
    style_image: Image.Image,
    style_scale: float = DEFAULT_STYLE_IP_SCALE,
    char_scale: float = DEFAULT_CHAR_IP_SCALE,
    char_multi_scale: float = DEFAULT_CHAR_MULTI_SCALE,
) -> Tuple[Image.Image, float, Optional[str]]:
    """そのコマで IP-Adapter に渡す画像・スケール・採用人物IDを返す。

    - 人物参照 sheet.png がある場合は、パネルの characters 順で最初の人物を主役として参照する。
    - 参照がなければ従来どおり共通 style_ref を使う（無人の風景は scale=0）。
    """
    chars = panel_character_ids(panel)
    candidates: List[Tuple[str, Path]] = []
    for cid in chars:
        sheet = get_character_sheet(cid, registry, manga_root)
        if sheet is not None:
            candidates.append((cid, sheet))
    if not candidates:
        scale = 0.0 if not chars else style_scale
        return style_image, scale, None
    cid, sheet = candidates[0]
    img = Image.open(sheet).convert("RGB")
    info = registry.get(cid, {})
    tags_probe = str(panel.get("sdxl_tags", "")) + " " + str(info.get("appearance_en", ""))
    is_female_solo = len(chars) == 1 and ("woman" in tags_probe.lower() or "girl" in tags_probe.lower() or "empress" in tags_probe.lower())
    has_lora = get_character_lora(cid, registry, manga_root) is not None
    if is_female_solo:
        scale = DEFAULT_FEMALE_IP_SCALE
    elif len(chars) == 1:
        scale = DEFAULT_CHAR_IP_SCALE_LORA if has_lora else char_scale
    else:
        scale = DEFAULT_CHAR_MULTI_SCALE_LORA if has_lora else char_multi_scale
    return img, scale, cid


def lora_triggers_for_panel(
    panel: Dict[str, Any],
    registry: Dict[str, Any],
    manga_root: str | Path,
) -> Tuple[List[str], List[str]]:
    """パネル内で LoRA が存在する人物の (char_ids, trigger_tokens) を返す。"""
    ids: List[str] = []
    triggers: List[str] = []
    for cid in panel_character_ids(panel):
        if get_character_lora(cid, registry, manga_root) is None:
            continue
        info = registry.get(cid, {})
        trig = str(info.get("trigger", f"zztj_{cid}"))
        ids.append(cid)
        if trig and trig not in triggers:
            triggers.append(trig)
    return ids, triggers


def inject_triggers_into_tags(tags: str, triggers: List[str]) -> str:
    """sdxl_tags の先頭カウント（例: 2boys）の直後にトリガートークンを差し込む。"""
    if not triggers:
        return tags
    parts = [p.strip() for p in tags.split(",") if p.strip()]
    insert = [t for t in triggers if t not in tags]
    if not insert:
        return tags
    # 先頭が人数タグならその直後、そうでなければ先頭
    count_like = {"1boy", "1girl", "2boys", "2girls", "3boys", "3girls", "multiple boys", "multiple girls", "no humans"}
    if parts and parts[0].lower() in count_like:
        return ", ".join([parts[0]] + insert + parts[1:])
    return ", ".join(insert + parts)


def activate_character_loras(pipe: Any, cid_to_trigger: Dict[str, str], manga_root: str | Path) -> None:
    """存在する人物LoRAをロードし、指定人物のアダプターだけを有効化する。"""
    global _LOADED_LORAS
    if not USE_CHARACTER_LORA:
        if _LOADED_LORAS:
            try:
                pipe.disable_lora()
            except Exception:
                pass
        return
    active_adapters: List[str] = []
    for cid, trigger in cid_to_trigger.items():
        p = Path(manga_root) / "characters" / cid / "lora.safetensors"
        if not p.is_file():
            continue
        adapter_name = trigger
        try:
            if adapter_name not in _LOADED_LORAS:
                pipe.load_lora_weights(str(p.parent), weight_name=p.name, adapter_name=adapter_name)
                _LOADED_LORAS.add(adapter_name)
            active_adapters.append(adapter_name)
        except Exception as e:
            print(f"[WARN] lora load failed {cid}: {e}", flush=True)
    if active_adapters:
        try:
            pipe.set_adapters(active_adapters, adapter_weights=[DEFAULT_CHAR_LORA_WEIGHT] * len(active_adapters))
        except Exception as e:
            print(f"[WARN] set_adapters failed: {e}", flush=True)
    elif _LOADED_LORAS:
        try:
            pipe.disable_lora()
        except Exception:
            pass
