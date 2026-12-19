"""script.json とコマ画像から A4 漫画ページ(HTML/PNG)・R2Lリーダー・A4 PDF を生成する組版エンジン。"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DictionaryObject, NameObject
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from layouts import PAGE_H, PAGE_W, get_layout, pick_sdxl_size, validate_page_layout
from style_presets import apply_manga_monochrome, build_panel_prompt

CLOSING_PUNCT = set("。、！？）」』…ー〜・.,!?)")
TCY_PATTERN = re.compile(r"([！？!?]{2,}|[!?])")


def find_browser() -> str:
    """ローカルの Edge または Chrome 実行ファイルパスを返す。"""
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Headless screenshot 用の Edge または Chrome が見つかりません。")


def split_vertical_columns(text: str, max_chars: int) -> List[str]:
    """禁則処理付きでテキストを縦書き列配列へ分割する。"""
    if "\n" in text:
        raw_lines = [line.strip() for line in text.split("\n") if line.strip()]
    else:
        raw_lines = [text.strip()]

    cols: List[str] = []
    for raw in raw_lines:
        buf = ""
        for ch in raw:
            if len(buf) >= max_chars and ch not in CLOSING_PUNCT:
                cols.append(buf)
                buf = ""
            buf += ch
        if buf:
            cols.append(buf)
    return cols if cols else [""]


def format_vertical_html(cols: List[str]) -> str:
    """縦書き列配列を縦中横(tcy)対応のHTMLスパン列に変換する。"""
    rendered_cols: List[str] = []
    for col in cols:
        escaped = html.escape(col)
        escaped = TCY_PATTERN.sub(r'<span class="tcy">\1</span>', escaped)
        rendered_cols.append(f'<span class="vcol">{escaped}</span>')
    return "".join(rendered_cols)


def estimate_balloon_size(
    cols: List[str],
    font_size: int,
    kind: str,
) -> Tuple[int, int]:
    """縦書き吹き出しの大まかな幅・高さを推定する（px）。"""
    num_cols = max(1, len(cols))
    max_len = max((len(c) for c in cols), default=1)
    line_step = int(font_size * 1.44)
    char_step = int(font_size * 1.08)

    if kind == "narration":
        pad_x, pad_y = 30, 30
    elif kind == "shout":
        # ギザギザの内側谷に文字が一切掛からないよう余白を厚く確保
        pad_x, pad_y = 84, 88
    elif kind == "sfx":
        pad_x, pad_y = 14, 14
    else:
        # 楕円の四隅のカーブに文字端が触れないよう左右・上下余白を十分確保
        pad_x, pad_y = 58, 62

    w = num_cols * line_step + pad_x
    h = max_len * char_step + pad_y
    if kind in ("speech", "thought"):
        w = max(w, 74)
        h = max(h, 90)
    return w, h


def place_dialogue_box(
    panel_rect: Tuple[int, int, int, int],
    box_w: int,
    box_h: int,
    pos: str,
    dx: int = 0,
    dy: int = 0,
    margin: int = 12,
) -> Tuple[int, int]:
    """コマ相対座標系 (0..pw, 0..ph) における吹き出し左上座標 (x, y) を計算する。"""
    _, _, pw, ph = panel_rect
    box_w = min(box_w, max(40, pw - margin * 2))
    box_h = min(box_h, max(40, ph - margin * 2))

    # 横位置 (r=右, c/m=中央, l=左)
    if pos in ("tr", "br", "rc", "rt", "rb"):
        x = pw - box_w - margin
    elif pos in ("tl", "bl", "lc", "lt", "lb"):
        x = margin
    else:
        x = (pw - box_w) // 2

    # 縦位置 (t=上, c/m=中央, b=下)
    if pos in ("tr", "tl", "tm", "tc", "rt", "lt"):
        y = margin
    elif pos in ("br", "bl", "bm", "bc", "rb", "lb"):
        y = ph - box_h - margin
    else:
        y = (ph - box_h) // 2

    x = max(6, min(pw - box_w - 6, x + dx))
    y = max(6, min(ph - box_h - 6, y + dy))
    return x, y


def build_shout_svg(w: int, h: int, spikes: int = 18) -> str:
    """叫び吹き出し用のギザギザSVG背景を生成する。"""
    cx, cy = w / 2.0, h / 2.0
    rx_out, ry_out = w / 2.0 - 2.0, h / 2.0 - 2.0
    rx_in, ry_in = rx_out * 0.85, ry_out * 0.86
    pts: List[str] = []
    total = spikes * 2
    for i in range(total):
        ang = (2.0 * math.pi * i) / total
        rx = rx_out if i % 2 == 0 else rx_in
        ry = ry_out if i % 2 == 0 else ry_in
        px = cx + rx * math.cos(ang)
        py = cy + ry * math.sin(ang)
        pts.append(f"{px:.1f},{py:.1f}")
    points_str = " ".join(pts)
    return (
        f'<svg class="shout-svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'preserveAspectRatio="none" aria-hidden="true">'
        f'<polygon points="{points_str}" fill="#ffffff" stroke="#111111" stroke-width="2.6" stroke-linejoin="miter"/>'
        f"</svg>"
    )


def build_tail_svg(tail_dir: str) -> str:
    """吹き出しの尻尾SVGを返す。"""
    if tail_dir in ("bl", "lb"):
        return '<svg class="tail tail-bl" viewBox="0 0 28 28"><path d="M22,0 Q14,16 2,26 Q18,18 27,4 Z" fill="#fff" stroke="#111" stroke-width="2.2"/><path d="M20,0 L28,4 L24,-2 Z" fill="#fff"/></svg>'
    if tail_dir in ("br", "rb"):
        return '<svg class="tail tail-br" viewBox="0 0 28 28"><path d="M6,0 Q14,16 26,26 Q10,18 1,4 Z" fill="#fff" stroke="#111" stroke-width="2.2"/><path d="M8,0 L0,4 L4,-2 Z" fill="#fff"/></svg>'
    if tail_dir in ("l", "left"):
        return '<svg class="tail tail-l" viewBox="0 0 28 20"><path d="M28,4 Q14,10 2,16 Q16,16 28,15 Z" fill="#fff" stroke="#111" stroke-width="2.2"/><rect x="25" y="3" width="4" height="13" fill="#fff"/></svg>'
    if tail_dir in ("r", "right"):
        return '<svg class="tail tail-r" viewBox="0 0 28 20"><path d="M0,4 Q14,10 26,16 Q12,16 0,15 Z" fill="#fff" stroke="#111" stroke-width="2.2"/><rect x="-1" y="3" width="4" height="13" fill="#fff"/></svg>'
    return '<svg class="tail tail-b" viewBox="0 0 24 26"><path d="M6,0 Q10,14 14,24 Q16,14 19,0 Z" fill="#fff" stroke="#111" stroke-width="2.2"/><rect x="5" y="-2" width="15" height="4" fill="#fff"/></svg>'


DEFAULT_POS_ORDER = ["tr", "tl", "br", "bl", "tm", "bm"]


def render_dialogue_item(
    panel_rect: Tuple[int, int, int, int],
    item: Dict[str, Any],
    idx: int,
) -> str:
    """1つのセリフ・ナレーション・描き文字のHTML断片を生成する。"""
    _, _, pw, ph = panel_rect
    kind = item.get("type", "speech")
    text = str(item.get("text", "")).strip()
    if not text:
        return ""

    default_fs = 21 if kind != "sfx" else 38
    if kind == "narration":
        default_fs = 19
    elif kind == "shout":
        default_fs = 23

    font_size = int(item.get("font_size", default_fs))

    # コマ高さから1列の最大文字数を決定（はみ出し防止）
    avail_h = max(120, ph - 72)
    auto_max_chars = max(5, min(12, int(avail_h / (font_size * 1.12))))
    max_chars = int(item.get("max_chars", auto_max_chars))

    cols = split_vertical_columns(text, max_chars)
    box_w, box_h = estimate_balloon_size(cols, font_size, kind)

    # 吹き出しが大きすぎてコマ幅・高さの大部分を塞ぐ場合はフォント縮小して再計算
    while (box_w > pw * 0.62 or box_h > ph * 0.78) and font_size > 14:
        font_size -= 2
        avail_h = max(100, ph - 60)
        auto_max_chars = max(5, min(13, int(avail_h / (font_size * 1.12))))
        max_chars = int(item.get("max_chars", auto_max_chars))
        cols = split_vertical_columns(text, max_chars)
        box_w, box_h = estimate_balloon_size(cols, font_size, kind)

    pos = str(item.get("pos", DEFAULT_POS_ORDER[idx % len(DEFAULT_POS_ORDER)]))
    dx = int(item.get("dx", 0))
    dy = int(item.get("dy", 0))
    bx, by = place_dialogue_box(panel_rect, box_w, box_h, pos, dx=dx, dy=dy)

    content_html = format_vertical_html(cols)

    if kind == "sfx":
        angle = int(item.get("angle", -10))
        return (
            f'<div class="sfx-box" style="left:{bx}px;top:{by}px;'
            f'font-size:{font_size}px;transform:rotate({angle}deg);">'
            f'{content_html}</div>'
        )

    if kind == "narration":
        return (
            f'<div class="narration-box" style="left:{bx}px;top:{by}px;'
            f'width:{box_w}px;height:{box_h}px;font-size:{font_size}px;">'
            f'<div class="vtext">{content_html}</div></div>'
        )

    if kind == "shout":
        svg_bg = build_shout_svg(box_w, box_h)
        return (
            f'<div class="shout-box" style="left:{bx}px;top:{by}px;'
            f'width:{box_w}px;height:{box_h}px;font-size:{font_size}px;">'
            f'{svg_bg}<div class="vtext">{content_html}</div></div>'
        )

    # speech / thought
    cls = "balloon thought" if kind == "thought" else "balloon speech"
    tail_html = ""
    if item.get("tail") and kind == "speech":
        tail_html = build_tail_svg(str(item["tail"]))

    return (
        f'<div class="{cls}" style="left:{bx}px;top:{by}px;'
        f'width:{box_w}px;height:{box_h}px;font-size:{font_size}px;">'
        f'<div class="vtext">{content_html}</div>{tail_html}</div>'
    )


PAGE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 1414px;
  height: 2000px;
  overflow: hidden;
  background: #ffffff;
  color: #111111;
  font-family: "BIZ UDMincho", "Yu Mincho", "MS PMincho", "Noto Serif JP", serif;
}
.page {
  position: relative;
  width: 1414px;
  height: 2000px;
  background: #ffffff;
  overflow: hidden;
}
.panel {
  position: absolute;
  border: 3.5px solid #111111;
  background: #ffffff;
  overflow: hidden;
}
.panel-art {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
  filter: grayscale(100%) contrast(1.16);
}
.panel-placeholder {
  position: absolute;
  inset: 0;
  background:
    linear-gradient(to right, rgba(0,0,0,0.035) 1px, transparent 1px) 0 0 / 32px 32px,
    linear-gradient(to bottom, rgba(0,0,0,0.035) 1px, transparent 1px) 0 0 / 32px 32px,
    #faf8f2;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 16px;
}
.ph-badge {
  position: absolute;
  top: 10px;
  left: 50%;
  transform: translateX(-50%);
  width: 28px;
  height: 28px;
  border-radius: 50%;
  border: 1.5px solid #888;
  background: rgba(255,255,255,0.92);
  color: #555;
  font-family: "BIZ UDGothic", "Yu Gothic", sans-serif;
  font-size: 12px;
  font-weight: bold;
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 2;
}
.ph-meta {
  background: rgba(255,255,255,0.9);
  border: 1px dashed #b9b2a0;
  border-radius: 4px;
  padding: 8px 10px;
  font-family: "BIZ UDGothic", "Yu Gothic", sans-serif;
  color: #444;
  font-size: 11.5px;
  line-height: 1.45;
  max-width: 74%;
  text-align: left;
}
.ph-meta .ph-shot {
  font-weight: bold;
  color: #6b5320;
  font-size: 12px;
  margin-bottom: 2px;
}
.ph-meta .ph-res {
  color: #888;
  font-size: 11px;
  margin-top: 2px;
}
.balloon {
  position: absolute;
  background: #ffffff;
  border: 2.2px solid #111111;
  border-radius: 44% / 38%;
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 10;
  box-shadow: 0 0 0 2px rgba(255,255,255,0.75);
}
.balloon.thought {
  border-style: dashed;
  border-width: 2.2px;
  border-radius: 42% / 38%;
}
.narration-box {
  position: absolute;
  background: #ffffff;
  border: 2.5px solid #111111;
  outline: 2px solid #ffffff;
  box-shadow: 3px 3px 0 #111111;
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 10;
}
.shout-box {
  position: absolute;
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 11;
  font-family: "BIZ UDGothic", "Yu Gothic", "MS PGothic", sans-serif;
  font-weight: 800;
}
.shout-svg {
  position: absolute;
  inset: 0;
  pointer-events: none;
}
.vtext {
  position: relative;
  z-index: 2;
  writing-mode: vertical-rl;
  text-orientation: upright;
  line-height: 1.42;
  letter-spacing: 0.04em;
  color: #111111;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  justify-content: center;
}
.vcol {
  display: block;
  white-space: nowrap;
}
.tcy {
  text-combine-upright: all;
  -webkit-text-combine: horizontal;
}
.sfx-box {
  position: absolute;
  z-index: 12;
  writing-mode: vertical-rl;
  text-orientation: upright;
  font-family: "BIZ UDGothic", "Yu Gothic", sans-serif;
  font-weight: 900;
  color: #111111;
  line-height: 1.1;
  letter-spacing: 0.06em;
  text-shadow:
    -3px -3px 0 #fff, 0 -3px 0 #fff, 3px -3px 0 #fff,
    -3px  0   0 #fff,                3px  0   0 #fff,
    -3px  3px 0 #fff, 0  3px 0 #fff, 3px  3px 0 #fff;
  pointer-events: none;
}
.tail {
  position: absolute;
  width: 24px;
  height: 24px;
  pointer-events: none;
  z-index: 3;
}
.tail-b  { bottom: -19px; left: 50%; transform: translateX(-50%); }
.tail-bl { bottom: -14px; left: 26%; }
.tail-br { bottom: -14px; right: 26%; }
.tail-l  { left: -21px; top: 52%; transform: translateY(-50%); }
.tail-r  { right: -21px; top: 52%; transform: translateY(-50%); }
.folio {
  position: absolute;
  bottom: 24px;
  font-family: "BIZ UDGothic", "Yu Gothic", sans-serif;
  font-size: 20px;
  font-weight: bold;
  color: #333333;
  letter-spacing: 0.08em;
}
.folio.left { left: 64px; }
.folio.right { right: 64px; }
.folio-title {
  position: absolute;
  bottom: 26px;
  left: 50%;
  transform: translateX(-50%);
  font-family: "BIZ UDMincho", "Yu Mincho", serif;
  font-size: 16px;
  color: #666666;
}
"""


def render_page_html(
    script: Dict[str, Any],
    page: Dict[str, Any],
    panels_dir: Path,
    cast_map: Dict[str, Any],
) -> Tuple[str, int, int]:
    """1ページ分のスタンドアロンHTMLと (生成済み画像数, 総コマ数) を返す。"""
    p_num = int(page["page"])
    layout_name = page["layout"]
    rects = get_layout(layout_name)
    validate_page_layout(rects)

    panels_data: List[Dict[str, Any]] = page["panels"]
    if len(panels_data) != len(rects):
        raise ValueError(
            f"Page {p_num}: layout '{layout_name}' expects {len(rects)} panels, got {len(panels_data)}"
        )

    panel_blocks: List[str] = []
    art_count = 0

    for k_idx, (rect, pdata) in enumerate(zip(rects, panels_data)):
        x, y, w, h = rect
        k_num = k_idx + 1
        img_name = f"p{p_num:02d}_k{k_num:02d}.png"
        img_path = panels_dir / img_name

        if img_path.exists():
            art_count += 1
            crop_pos = html.escape(str(pdata.get("crop_pos", "center 25%")))
            art_html = (
                f'<img class="panel-art" src="../panels/{img_name}" '
                f'alt="Page {p_num} Panel {k_num}" style="object-position:{crop_pos};">'
            )
        else:
            sdxl_w, sdxl_h = pick_sdxl_size(w, h)
            shot_ja = html.escape(str(pdata.get("shot_ja", "")))
            scene_ja = html.escape(str(pdata.get("scene_ja", "")))
            chars_ja = "・".join(
                cast_map[cid]["name"] for cid in pdata.get("characters", []) if cid in cast_map
            )
            chars_line = f'<div>登場: {html.escape(chars_ja)}</div>' if chars_ja else ""
            art_html = (
                f'<div class="panel-placeholder">'
                f'<div class="ph-badge">{k_num}</div>'
                f'<div class="ph-meta">'
                f'<div class="ph-shot">【コマ{k_num} / {shot_ja}】</div>'
                f'<div>{scene_ja}</div>'
                f'{chars_line}'
                f'<div class="ph-res">SDXL推奨: {sdxl_w}×{sdxl_h}</div>'
                f'</div></div>'
            )

        dialogues = pdata.get("dialogue", [])
        dlg_html = "".join(
            render_dialogue_item(rect, item, d_idx) for d_idx, item in enumerate(dialogues)
        )

        panel_blocks.append(
            f'<div class="panel" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;">'
            f'{art_html}{dlg_html}</div>'
        )

    # 右綴じ漫画のノンブル配置: 奇数ページは左開き側（左下）、偶数ページは右開き側（右下）
    folio_side = "left" if p_num % 2 == 1 else "right"
    title_text = html.escape(f'{script.get("title", "")} — {page.get("subtitle", "")}')
    doc = (
        '<!doctype html><html lang="ja"><head><meta charset="utf-8">'
        f'<title>Page {p_num:02d} - {html.escape(script.get("title", ""))}</title>'
        f'<style>{PAGE_CSS}</style></head><body>'
        '<div class="page">'
        + "".join(panel_blocks)
        + f'<div class="folio {folio_side}">{p_num}</div>'
        + f'<div class="folio-title">{title_text}</div>'
        + '</div></body></html>'
    )
    return doc, art_count, len(rects)


def html_to_png(browser_exe: str, html_path: Path, png_path: Path) -> None:
    """Headless Edge/Chrome で HTML を 1414x2000 の PNG に変換する。"""
    uri = html_path.resolve().as_uri()
    cmd = [
        browser_exe,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--window-size={PAGE_W},{PAGE_H}",
        "--force-device-scale-factor=1",
        "--virtual-time-budget=2000",
        f"--screenshot={str(png_path.resolve())}",
        uri,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not png_path.exists():
        raise RuntimeError(f"PNG化に失敗しました ({html_path.name}): {res.stderr}")

    with Image.open(png_path) as im:
        if im.size != (PAGE_W, PAGE_H):
            # ウィンドウ装飾等の余剰分が万が一混入した場合は厳密サイズに補正
            fixed = im.crop((0, 0, min(im.width, PAGE_W), min(im.height, PAGE_H)))
            if fixed.size != (PAGE_W, PAGE_H):
                canvas_img = Image.new("RGB", (PAGE_W, PAGE_H), (255, 255, 255))
                canvas_img.paste(fixed, (0, 0))
                fixed = canvas_img
            fixed.save(png_path, format="PNG")


def build_reader_html(
    script: Dict[str, Any],
    pages_meta: List[Dict[str, Any]],
) -> str:
    """右→左（R2L）めくり・単ページ/見開き切替付きの Web 漫画リーダー HTML を生成する。"""
    # ページ画像の更新がブラウザキャッシュ（max-age）で反映されないよう、
    # リーダー内の画像URLには内容ハッシュ由来のキャッシュバスターを付ける。
    reader_pages = []
    for p in pages_meta:
        q = dict(p)
        ver = q.pop("ver", "")
        if ver:
            q["png"] = f'{q["png"]}?v={ver}'
        reader_pages.append(q)
    pages_json = json.dumps(reader_pages, ensure_ascii=False)
    title = html.escape(str(script.get("title", "資治通鑑 漫画")))
    subtitle = html.escape(str(script.get("subtitle", "")))
    return f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} — R2L 漫画リーダー</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: #1d1c1a;
    color: #efeae0;
    font-family: "BIZ UDGothic", "Yu Gothic", Meiryo, sans-serif;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }}
  header {{
    background: #282520;
    border-bottom: 1px solid #443e34;
    padding: 10px 18px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .title-wrap h1 {{ margin: 0; font-size: 17px; color: #f5e6c4; }}
  .title-wrap p {{ margin: 2px 0 0; font-size: 12px; color: #b8ae9c; }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}
  button, select, a.btn {{
    background: #3a352d;
    color: #f5efe3;
    border: 1px solid #6b5d47;
    border-radius: 5px;
    padding: 7px 13px;
    font: inherit;
    font-size: 13px;
    cursor: pointer;
    text-decoration: none;
  }}
  button:hover:not(:disabled), a.btn:hover {{ background: #52493b; }}
  button:disabled {{ opacity: 0.4; cursor: default; }}
  button.active {{ background: #9d7b36; border-color: #c9a24e; color: #fff; font-weight: bold; }}
  .status-pill {{
    font-size: 12px;
    background: #2f2c26;
    border: 1px solid #554c3c;
    padding: 5px 10px;
    border-radius: 999px;
    color: #d8cdb8;
  }}
  main {{
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 16px;
  }}
  .zoom-controls {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }}
  .zoom-controls button {{
    padding: 7px 10px;
    min-width: 36px;
  }}
  #zoomReset {{
    min-width: 62px;
    font-variant-numeric: tabular-nums;
  }}
  #fullscreenBtn {{
    min-width: 82px;
  }}
  .stage {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    width: 100%;
    max-width: 100%;
    max-height: calc(100vh - 150px);
    overflow: auto;
    padding: 4px;
    scrollbar-width: thin;
    scrollbar-color: #6b5d47 #22201d;
  }}
  .stage.is-zoomed {{
    align-items: flex-start;
    justify-content: flex-start;
  }}
  /* 日本の漫画と同じ右→左の見開き配置（左要素=次ページ、右要素=前ページ） */
  .stage img {{
    height: calc(var(--fit-h, calc(100vh - 158px)) * var(--zoom, 1));
    width: auto;
    max-width: none;
    max-height: none;
    flex: 0 0 auto;
    background: #fff;
    box-shadow: 0 10px 30px rgba(0,0,0,0.55);
    cursor: pointer;
  }}
  .stage:fullscreen {{
    width: 100vw;
    height: 100vh;
    max-width: 100vw;
    max-height: 100vh;
    padding: 12px;
    background: #11100f;
  }}
  .stage:fullscreen img {{
    box-shadow: 0 0 24px rgba(0,0,0,0.8);
  }}
  .caption-bar {{
    margin-top: 10px;
    font-size: 13px;
    color: #cfc5b4;
    text-align: center;
  }}
  footer {{
    text-align: center;
    padding: 8px 14px 14px;
    font-size: 12px;
    color: #9e9585;
  }}
</style>
</head>
<body>
<header>
  <div class="title-wrap">
    <h1>{title} <small style="font-weight:normal;color:#cfc5b4;">{subtitle}</small></h1>
    <p>右綴じ・右から左へ読む（←キーで次のページ / →キーで前のページ ／ ＋−で紙面拡大縮小 ／ Fで全画面）</p>
  </div>
  <div class="controls">
    <button id="nextBtn">← 次のページ</button>
    <span class="status-pill" id="posLabel">1 / {len(pages_meta)}</span>
    <button id="prevBtn">前のページ →</button>
    <select id="pageSelect" aria-label="ページ選択"></select>
    <button id="modeSingle" class="active">単ページ</button>
    <button id="modeSpread">見開き（R2L）</button>
    <span class="zoom-controls" role="group" aria-label="紙面の拡大縮小">
      <button type="button" id="zoomOut" aria-label="紙面を縮小" title="紙面を縮小（−キー / Ctrl+ホイール下）">−</button>
      <button type="button" id="zoomReset" aria-label="紙面の表示倍率を100%に戻す" title="表示倍率を100%に戻す（0キー）">100%</button>
      <button type="button" id="zoomIn" aria-label="紙面を拡大" title="紙面を拡大（＋キー / Ctrl+ホイール上）">＋</button>
    </span>
    <button type="button" id="fullscreenBtn" aria-label="紙面だけを全画面表示" aria-pressed="false" title="紙面だけを全画面表示（Fキー / Escで終了）">全画面</button>
    <a class="btn" href="print.html" target="_blank">全ページ印刷</a>
    <a class="btn" href="manga.pdf" target="_blank">A4 PDF</a>
  </div>
</header>
<main>
  <div id="stage" class="stage"></div>
  <div id="captionBar" class="caption-bar"></div>
</main>
<footer>画像左側クリックまたは「←」キーで次へ進みます ／ ＋−ボタン・Ctrl+ホイールで紙面だけ拡大縮小 ／ 「全画面」またはFキーで紙面だけ全画面表示（Escで終了）</footer>
<script>
const PAGES = {pages_json};
let idx = 0;
let spread = false;

const stage = document.getElementById('stage');
const posLabel = document.getElementById('posLabel');
const captionBar = document.getElementById('captionBar');
const pageSelect = document.getElementById('pageSelect');
const nextBtn = document.getElementById('nextBtn');
const prevBtn = document.getElementById('prevBtn');
const modeSingle = document.getElementById('modeSingle');
const modeSpread = document.getElementById('modeSpread');
const zoomOut = document.getElementById('zoomOut');
const zoomIn = document.getElementById('zoomIn');
const zoomReset = document.getElementById('zoomReset');
const fullscreenBtn = document.getElementById('fullscreenBtn');
const MIN_ZOOM = 0.5, MAX_ZOOM = 3.0, ZOOM_STEP = 0.25;
let zoom = 1;

PAGES.forEach((p, i) => {{
  const opt = document.createElement('option');
  opt.value = i;
  opt.textContent = `P${{p.page}}: ${{p.subtitle}} (${{p.artCount}}/${{p.panelCount}}画)`;
  pageSelect.appendChild(opt);
}});

function render() {{
  stage.innerHTML = '';
  stage.className = spread ? 'stage spread' : 'stage';
  if (!spread) {{
    const p = PAGES[idx];
    const img = document.createElement('img');
    img.src = p.png;
    img.alt = `Page ${{p.page}}`;
    img.title = '左半分をクリックで次のページ / 右半分をクリックで前のページ';
    img.onclick = (e) => {{
      const r = img.getBoundingClientRect();
      if (e.clientX - r.left < r.width / 2) move(1);
      else move(-1);
    }};
    stage.appendChild(img);
    posLabel.textContent = `${{p.page}} / ${{PAGES.length}}`;
    captionBar.textContent = `第${{p.page}}ページ「${{p.subtitle}}」（${{p.panelCount}}コマ / 画像生成済: ${{p.artCount}}/${{p.panelCount}}）`;
    pageSelect.value = String(idx);
    prevBtn.disabled = idx === 0;
    nextBtn.disabled = idx >= PAGES.length - 1;
  }} else {{
    // R2L見開き: 右側に若いページ(rightIdx)、左側に次のページ(leftIdx)
    const rightIdx = idx % 2 === 0 ? idx : idx - 1;
    const leftIdx = rightIdx + 1;
    if (leftIdx < PAGES.length) {{
      const pL = PAGES[leftIdx];
      const imgL = document.createElement('img');
      imgL.src = pL.png;
      imgL.alt = `Page ${{pL.page}}`;
      imgL.onclick = () => move(2);
      stage.appendChild(imgL);
    }}
    const pR = PAGES[rightIdx];
    const imgR = document.createElement('img');
    imgR.src = pR.png;
    imgR.alt = `Page ${{pR.page}}`;
    imgR.onclick = () => move(-2);
    stage.appendChild(imgR);

    const shown = leftIdx < PAGES.length ? `P${{pR.page}}〜P${{PAGES[leftIdx].page}}` : `P${{pR.page}}`;
    posLabel.textContent = `${{shown}} / ${{PAGES.length}}`;
    captionBar.textContent = leftIdx < PAGES.length
      ? `見開き（右→左）：P${{pR.page}}「${{pR.subtitle}}」 ／ P${{PAGES[leftIdx].page}}「${{PAGES[leftIdx].subtitle}}」`
      : `P${{pR.page}}「${{pR.subtitle}}」`;
    pageSelect.value = String(rightIdx);
    prevBtn.disabled = rightIdx === 0;
    nextBtn.disabled = leftIdx >= PAGES.length - 1;
  }}
  applyZoom();
}}

function pageAspect() {{
  const im = stage.querySelector('img');
  if (im && im.naturalWidth > 0 && im.naturalHeight > 0) return im.naturalWidth / im.naturalHeight;
  return 1414 / 2000;
}}

function computeFitHeight() {{
  const fs = document.fullscreenElement === stage;
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const pad = fs ? 24 : 8;
  const availH = Math.max(120, (fs ? vh : vh - 150) - pad);
  let availW;
  if (spread) {{
    const stageW = fs ? vw - 24 : vw - 32;
    availW = Math.max(80, (stageW - 6) / 2 - pad);
  }} else {{
    availW = Math.max(80, (fs ? vw - 24 : vw - 32) - pad);
  }}
  const asp = pageAspect();
  return Math.max(120, Math.min(availH, availW / asp));
}}

function applyZoom() {{
  const fitH = computeFitHeight();
  stage.style.setProperty('--fit-h', fitH.toFixed(1) + 'px');
  stage.style.setProperty('--zoom', String(zoom));
  stage.classList.toggle('is-zoomed', zoom > 1.001);
  zoomReset.textContent = Math.round(zoom * 100) + '%';
  zoomOut.disabled = zoom <= MIN_ZOOM + 0.001;
  zoomIn.disabled = zoom >= MAX_ZOOM - 0.001;
}}

function setZoom(v) {{
  zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Math.round(v * 100) / 100));
  applyZoom();
}}
function stepZoom(dir) {{ setZoom(zoom + dir * ZOOM_STEP); }}

zoomOut.onclick = () => stepZoom(-1);
zoomIn.onclick = () => stepZoom(1);
zoomReset.onclick = () => {{ setZoom(1); stage.scrollTo(0, 0); }};

if (stage.requestFullscreen) {{
  fullscreenBtn.onclick = () => {{
    if (document.fullscreenElement === stage) {{
      document.exitFullscreen();
    }} else {{
      stage.requestFullscreen().catch(() => {{}});
    }}
  }};
  document.addEventListener('fullscreenchange', () => {{
    const fs = document.fullscreenElement === stage;
    fullscreenBtn.textContent = fs ? '全画面終了' : '全画面';
    fullscreenBtn.setAttribute('aria-pressed', fs ? 'true' : 'false');
    requestAnimationFrame(() => applyZoom());
  }});
}} else {{
  fullscreenBtn.hidden = true;
}}

stage.addEventListener('load', () => applyZoom(), true);
window.addEventListener('resize', () => applyZoom());

// Ctrl+ホイール／トラックパッドのピンチはブラウザ拡大を止め、紙面だけを拡大縮小
document.addEventListener('wheel', (e) => {{
  if (!e.ctrlKey) return;
  e.preventDefault();
  stepZoom(e.deltaY < 0 ? 1 : -1);
}}, {{ passive: false }});

function move(delta) {{
  if (spread) {{
    const base = idx % 2 === 0 ? idx : idx - 1;
    idx = Math.max(0, Math.min(PAGES.length - 1, base + (delta > 0 ? 2 : -2)));
  }} else {{
    idx = Math.max(0, Math.min(PAGES.length - 1, idx + delta));
  }}
  render();
  window.scrollTo(0, 0);
}}

nextBtn.onclick = () => move(1);
prevBtn.onclick = () => move(-1);
pageSelect.onchange = () => {{ idx = Number(pageSelect.value); render(); }};
modeSingle.onclick = () => {{ spread = false; modeSingle.classList.add('active'); modeSpread.classList.remove('active'); stage.scrollTo(0, 0); render(); }};
modeSpread.onclick = () => {{ spread = true; modeSpread.classList.add('active'); modeSingle.classList.remove('active'); stage.scrollTo(0, 0); render(); }};

document.addEventListener('keydown', (e) => {{
  // ブラウザのページ拡大（Ctrl＋＋/−/0）を抑止し、紙面だけを拡大縮小
  if (e.ctrlKey && (e.key === '+' || e.key === '=' || e.key === '-' || e.key === '_' || e.key === '0')) {{
    e.preventDefault();
    if (e.key === '0') {{ setZoom(1); stage.scrollTo(0, 0); }}
    else if (e.key === '+' || e.key === '=') stepZoom(1);
    else stepZoom(-1);
    return;
  }}
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === 'ArrowLeft') {{ e.preventDefault(); move(1); }}
  if (e.key === 'ArrowRight') {{ e.preventDefault(); move(-1); }}
  if (e.key === '+' || e.key === '=') {{ e.preventDefault(); stepZoom(1); }}
  if (e.key === '-' || e.key === '_') {{ e.preventDefault(); stepZoom(-1); }}
  if (e.key === '0') {{ e.preventDefault(); setZoom(1); stage.scrollTo(0, 0); }}
  if (e.key === 'f' || e.key === 'F') {{
    if (!fullscreenBtn.hidden) {{ e.preventDefault(); fullscreenBtn.click(); }}
  }}
}});

render();
</script>
</body>
</html>
"""


def build_print_html(script: Dict[str, Any], pages_meta: List[Dict[str, Any]]) -> str:
    """A4印刷用の連続表示HTMLを生成する。"""
    title = html.escape(str(script.get("title", "資治通鑑 漫画")))
    imgs = "\n".join(
        f'<section class="sheet"><img src="{p["png"]}" alt="Page {p["page"]}"></section>'
        for p in pages_meta
    )
    return f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>{title} — 印刷用（A4）</title>
<style>
  @page {{ size: A4 portrait; margin: 0; }}
  body {{ margin: 0; background: #e5e2da; }}
  .sheet {{
    width: 210mm;
    height: 297mm;
    margin: 12px auto;
    background: #fff;
    box-shadow: 0 4px 16px rgba(0,0,0,0.25);
    page-break-after: always;
  }}
  .sheet img {{ width: 100%; height: 100%; display: block; object-fit: contain; }}
  @media print {{
    body {{ background: #fff; }}
    .sheet {{ margin: 0; box-shadow: none; }}
  }}
</style>
</head>
<body>
{imgs}
</body>
</html>
"""


def export_a4_pdf(
    script: Dict[str, Any],
    png_paths: List[Path],
    pdf_path: Path,
) -> None:
    """A4判・右綴じ(/Direction /R2L) PDFを生成して検証する。"""
    width, height = A4  # 595.27 x 841.89 pt
    stream = io.BytesIO()
    c = canvas.Canvas(stream, pagesize=A4, invariant=1, pageCompression=1)
    c.setTitle(str(script.get("title", "資治通鑑 漫画")))
    c.setAuthor(str(script.get("author", "司馬光（編） / AI漫画化")))
    c.setSubject(f"{len(png_paths)} pages / A4 / R2L")

    for src in png_paths:
        with Image.open(src) as im:
            if im.size != (PAGE_W, PAGE_H):
                raise AssertionError(f"PNGサイズ不正: {src.name} {im.size} != {(PAGE_W, PAGE_H)}")
        ir = ImageReader(str(src))
        iw, ih = ir.getSize()
        scale = min(width / iw, height / ih)
        dw, dh = iw * scale, ih * scale
        c.drawImage(ir, (width - dw) / 2, (height - dh) / 2, width=dw, height=dh)
        c.showPage()
    c.save()

    stream.seek(0)
    writer = PdfWriter()
    writer.clone_document_from_reader(PdfReader(stream))
    writer.root_object[NameObject("/ViewerPreferences")] = DictionaryObject(
        {NameObject("/Direction"): NameObject("/R2L")}
    )
    writer.page_layout = "/TwoPageRight"

    tmp = pdf_path.with_suffix(".pdf.tmp")
    with tmp.open("wb") as fp:
        writer.write(fp)
    tmp.replace(pdf_path)

    # 検証
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == len(png_paths), "PDFページ数不一致"
    assert reader.trailer["/Root"]["/ViewerPreferences"]["/Direction"] == "/R2L", "R2L設定欠落"
    for page in reader.pages:
        assert abs(float(page.mediabox.width) - width) < 0.1
        assert abs(float(page.mediabox.height) - height) < 0.1
    print(f"PASS: A4 PDF exported ({len(png_paths)} pages, /Direction /R2L) -> {pdf_path}")


def build_work(work_dir: Path, apply_mono: bool = False) -> None:
    """指定された作品フォルダ (script.json を含む) をビルドする。"""
    script_path = work_dir / "script.json"
    if not script_path.exists():
        raise FileNotFoundError(f"script.json が見つかりません: {script_path}")

    script = json.loads(script_path.read_text(encoding="utf-8"))
    panels_dir = work_dir / "panels"
    output_dir = work_dir / "output"
    panels_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    if apply_mono:
        for img_file in sorted(panels_dir.glob("p*_k*.png")):
            apply_manga_monochrome(img_file)

    cast_map = script.get("cast", {})
    pages = script.get("pages", [])
    if not pages:
        raise ValueError("script.json に pages が定義されていません。")

    browser_exe = find_browser()
    pages_meta: List[Dict[str, Any]] = []
    png_paths: List[Path] = []
    prompts_dump: List[Dict[str, Any]] = []

    for page in pages:
        p_num = int(page["page"])
        html_str, art_count, panel_count = render_page_html(script, page, panels_dir, cast_map)
        html_file = output_dir / f"page-{p_num:02d}.html"
        png_file = output_dir / f"page-{p_num:02d}.png"
        html_file.write_text(html_str, encoding="utf-8")
        html_to_png(browser_exe, html_file, png_file)

        rects = get_layout(page["layout"])
        for k_idx, (rect, pdata) in enumerate(zip(rects, page["panels"])):
            sdxl_w, sdxl_h = pick_sdxl_size(rect[2], rect[3])
            p_prompts = build_panel_prompt(script, pdata)
            prompts_dump.append({
                "id": f"p{p_num:02d}_k{k_idx + 1:02d}",
                "page": p_num,
                "panel": k_idx + 1,
                "sdxl_size": [sdxl_w, sdxl_h],
                "positive": p_prompts["positive"],
                "negative": p_prompts["negative"],
            })

        pages_meta.append({
            "page": p_num,
            "subtitle": page.get("subtitle", ""),
            "png": png_file.name,
            "html": html_file.name,
            "panelCount": panel_count,
            "artCount": art_count,
            "ver": hashlib.md5(png_file.read_bytes()).hexdigest()[:10],
        })
        png_paths.append(png_file)
        print(f"Rendered Page {p_num:02d} ({panel_count} panels, art {art_count}/{panel_count}) -> {png_file.name}")

    # リーダー・印刷HTML・プロンプト一覧・A4 PDF 出力
    (output_dir / "reader.html").write_text(build_reader_html(script, pages_meta), encoding="utf-8")
    (output_dir / "print.html").write_text(build_print_html(script, pages_meta), encoding="utf-8")
    (work_dir / "resolved_prompts.json").write_text(
        json.dumps(prompts_dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    export_a4_pdf(script, png_paths, output_dir / "manga.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description="資治通鑑 漫画組版＆A4 PDF生成ツール")
    parser.add_argument("work_dir", type=Path, help="作品フォルダーパス (例: manga/works/vol01)")
    parser.add_argument(
        "--monochrome",
        action="store_true",
        help="panels/*.png に白黒漫画トーン補正を上書き適用してから組版する",
    )
    args = parser.parse_args()
    build_work(args.work_dir.resolve(), apply_mono=args.monochrome)


if __name__ == "__main__":
    main()
