"""A4判・日本漫画（逆Z字進行）向けコマ割り定義と幾何検証モジュール。"""

from __future__ import annotations

from typing import Dict, List, Tuple

# A4 (210mm x 297mm, 比率 1 : 1.4142) に合わせたピクセルキャンバス
PAGE_W = 1414
PAGE_H = 2000

MARGIN_X = 64
MARGIN_TOP = 64
MARGIN_BOTTOM = 76

DRAW_X = MARGIN_X
DRAW_Y = MARGIN_TOP
DRAW_W = PAGE_W - MARGIN_X * 2        # 1286
DRAW_H = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM  # 1860

# ガター規約: 段間ガター (GAP_V) > コマ間ガター (GAP_H) で右→左の視線誘導を明確にする
GAP_V = 28
GAP_H = 18

SDXL_RESOLUTIONS: List[Tuple[int, int]] = [
    (1344, 768),
    (1216, 832),
    (1152, 896),
    (1024, 1024),
    (896, 1152),
    (832, 1216),
    (768, 1344),
]

Rect = Tuple[int, int, int, int]


def _make_rows(row_specs: List[Tuple[int, List[int]]]) -> List[Rect]:
    """段ごとの高さと左→右の幅比率リストから、逆Z順 (右→左、上→下) の矩形リストを生成する。"""
    num_rows = len(row_specs)
    total_h = sum(h for h, _ in row_specs) + GAP_V * (num_rows - 1)
    if total_h != DRAW_H:
        raise ValueError(f"Row heights sum mismatch: {total_h} != {DRAW_H}")

    panels: List[Rect] = []
    cur_y = DRAW_Y
    for row_h, widths_lr in row_specs:
        num_cols = len(widths_lr)
        total_w = sum(widths_lr) + GAP_H * (num_cols - 1)
        if total_w != DRAW_W:
            raise ValueError(f"Col widths sum mismatch: {total_w} != {DRAW_W}")

        # 左→右の座標を確定した後、右→左の順で登録して逆Z順にする
        row_rects: List[Rect] = []
        cur_x = DRAW_X
        for col_w in widths_lr:
            row_rects.append((cur_x, cur_y, col_w, row_h))
            cur_x += col_w + GAP_H
        panels.extend(reversed(row_rects))
        cur_y += row_h + GAP_V

    return panels


LAYOUT_TEMPLATES: Dict[str, List[Rect]] = {
    # 6コマ・基本3段 (2+2+2): 左右比を互い違いに変化
    "6_classic": _make_rows([
        (600, [548, 720]),
        (620, [720, 548]),
        (584, [600, 668]),
    ]),
    # 6コマ・上段ぶち抜き導入大ゴマ (1+2+3)
    "6_wide_top": _make_rows([
        (520, [1286]),
        (620, [600, 668]),
        (664, [415, 415, 420]),
    ]),
    # 6コマ・下段ぶち抜き決めゴマ (2+3+1)
    "6_wide_bottom": _make_rows([
        (580, [588, 680]),
        (624, [415, 415, 420]),
        (600, [1286]),
    ]),
    # 7コマ・劇画展開 (2+3+2)
    "7_dramatic": _make_rows([
        (580, [558, 710]),
        (614, [410, 410, 430]),
        (610, [680, 588]),
    ]),
    # 7コマ・冒頭大ゴマ＋テンポ展開 (1+3+3)
    "7_opening": _make_rows([
        (540, [1286]),
        (634, [410, 410, 430]),
        (630, [430, 410, 410]),
    ]),
    # 5コマ・大ゴマ重視 (1+2+2)
    "5_impact": _make_rows([
        (580, [1286]),
        (610, [588, 680]),
        (614, [700, 568]),
    ]),
    # 8コマ・密度高めの会話・急展開 (2+2+2+2)
    "8_dense": _make_rows([
        (440, [588, 680]),
        (446, [700, 568]),
        (446, [568, 700]),
        (444, [680, 588]),
    ]),
}


def get_layout(name: str) -> List[Rect]:
    """テンプレート名からコマ矩形リスト (x, y, w, h) を返す。"""
    if name not in LAYOUT_TEMPLATES:
        available = ", ".join(sorted(LAYOUT_TEMPLATES.keys()))
        raise KeyError(f"Unknown layout '{name}'. Available: {available}")
    return list(LAYOUT_TEMPLATES[name])


def _rects_overlap(a: Rect, b: Rect) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def validate_page_layout(panels: List[Rect]) -> None:
    """1ページ分のコマ配列が 5〜8 コマ・描画域内・重複なし・厳密な逆Z順であることを検証する。"""
    if not (5 <= len(panels) <= 8):
        raise ValueError(f"1ページのコマ数は5〜8個である必要があります（現在: {len(panels)}）")

    for idx, rect in enumerate(panels):
        x, y, w, h = rect
        if w <= 0 or h <= 0:
            raise ValueError(f"コマ {idx + 1} のサイズが不正です: {rect}")
        if x < DRAW_X or y < DRAW_Y or x + w > DRAW_X + DRAW_W or y + h > DRAW_Y + DRAW_H:
            raise ValueError(f"コマ {idx + 1} が描画領域外です: {rect}")

    for i in range(len(panels)):
        for j in range(i + 1, len(panels)):
            if _rects_overlap(panels[i], panels[j]):
                raise ValueError(f"コマ {i + 1} とコマ {j + 1} が重なっています")

    # 逆Z順の検査: 同じ段なら右→左 (prev.x > curr.x)、段が移るなら上から下 (curr.y >= prev.y + prev.h)
    for i in range(1, len(panels)):
        px, py, pw, ph = panels[i - 1]
        cx, cy, cw, ch = panels[i]
        same_row = abs(py - cy) < min(ph, ch) * 0.5
        if same_row:
            if not (px >= cx + cw):
                raise ValueError(
                    f"逆Z順違反: コマ {i} -> {i + 1} が右から左へ進んでいません ({panels[i - 1]} -> {panels[i]})"
                )
        else:
            if not (cy >= py + ph):
                raise ValueError(
                    f"逆Z順違反: コマ {i} -> {i + 1} が上の段から下の段へ進んでいません ({panels[i - 1]} -> {panels[i]})"
                )


def pick_sdxl_size(w: int, h: int) -> Tuple[int, int]:
    """コマの縦横比に最も近い SDXL 推奨解像度 (width, height) を返す。"""
    target_ratio = w / h
    return min(SDXL_RESOLUTIONS, key=lambda wh: abs((wh[0] / wh[1]) - target_ratio))


if __name__ == "__main__":
    for tpl_name, rects in LAYOUT_TEMPLATES.items():
        validate_page_layout(rects)
        sizes = [pick_sdxl_size(w, h) for _, _, w, h in rects]
        print(f"OK: {tpl_name} ({len(rects)} panels) -> SDXL sizes: {sizes}")
