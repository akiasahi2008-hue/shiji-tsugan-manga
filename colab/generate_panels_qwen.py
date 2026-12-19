# -*- coding: utf-8 -*-
"""Qwen-Image 2.1 Turbo で 1 巻分のキャラシート（未生成分）と全コマを生成する Colab 用スクリプト。

Colab の L4 (High-RAM) ランタイムで実行する。事前に Google Drive をマウントしておくこと。
出力は Drive 上の作業ディレクトリ（既定: 史書/_tmp_qwen_<vol>）に保存し、公開物は変更しない。

- モデル: Qwen/Qwen-Image-2.1-Turbo / 4 steps / bf16 / enable_sequential_cpu_offload()
  実測: 約 48 秒/コマ（L4）。8 steps にしても出力は同一で時間だけ増えるため 4 steps 固定。
- 参照: characters/<id>/sheet_qwen.png を優先（無ければ sheet.png）。シートは最大 10 枚。
- プロンプト: works/<vol>/qwen_prompts.json の scene_en ＋ characters/character_identities.json の
  識別カード ＋ 位置指定（Reference image N shows ... / Draw X on the left ...）。
- モノクロ後処理: apply_manga_monochrome(white_point=170, gamma=0.50)（Qwen 用・既存 SDXL 設定は不変）。
"""
import gc
import json
import os
import pathlib
import sys
import time

import torch
from PIL import Image

# ---- 設定 -------------------------------------------------------------------
VOL = os.environ.get('QWEN_VOL', 'vol01')
MANGA_D = pathlib.Path('/content/drive/MyDrive/史書/資治通鑑/manga')
TMP = pathlib.Path('/content/drive/MyDrive/史書/_tmp_qwen_page1_v2')
OUT = pathlib.Path(f'/content/drive/MyDrive/史書/_tmp_qwen_{VOL}')
SHEETS = TMP / 'sheets'  # 既存の Qwen シートを優先利用（無ければ characters/<id>/sheet_qwen.png）
RAW = OUT / 'raw'
PANELS = OUT / 'panels'
RAW.mkdir(parents=True, exist_ok=True)
PANELS.mkdir(parents=True, exist_ok=True)

MODEL_ID = 'Qwen/Qwen-Image-2.1-Turbo'
STEPS = 4
SHEET_STEPS = 24
SHEET_SIZE = 896
SEED_BASE = 960000
SEED_SHEET = 920000
WP, GAMMA = 170, 0.50

sys.path.insert(0, str(MANGA_D / 'engine'))
import qwen_presets as qp  # noqa: E402
from layouts import get_layout  # noqa: E402
from style_presets import apply_manga_monochrome  # noqa: E402

# ---- モデル読み込み（同一ランタイム内では再利用） ---------------------------
if globals().get('QWEN_MODEL_ID') != MODEL_ID or 'pipe' not in globals():
    if 'pipe' in globals():
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    from diffusers import QwenImage21Pipeline
    t0 = time.time()
    pipe = QwenImage21Pipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    print('LOADED', MODEL_ID, round(time.time() - t0, 1), 's', flush=True)
    pipe.enable_sequential_cpu_offload()  # enable_model_cpu_offload は OOM
    try:
        pipe.vae.enable_tiling()
    except Exception as e:
        print('vae tiling', e, flush=True)
    QWEN_MODEL_ID = MODEL_ID
else:
    print('PIPE_ALREADY_LOADED', MODEL_ID, flush=True)

# ---- 脚本・プロンプト・識別カード -------------------------------------------
sc = json.loads((MANGA_D / 'works' / VOL / 'script.json').read_text(encoding='utf-8'))
pr_path = MANGA_D / 'works' / VOL / 'qwen_prompts.json'
pr = json.loads(pr_path.read_text(encoding='utf-8')) if pr_path.exists() else {}
ids = qp.load_identities(MANGA_D / 'characters/character_identities.json')

# ---- 1. キャラシート（Qwen 版が無いキャラのみ生成） -------------------------
SHEET_IDS = list(dict.fromkeys(
    [cid for cid in (sc.get('cast') or {}).keys()]
    + [cid for pg in sc['pages'] for p in pg['panels'] for cid in (p.get('characters') or [])]
))
for cid in SHEET_IDS:
    repo_path = MANGA_D / 'characters' / cid / 'sheet_qwen.png'
    tmp_path = SHEETS / f'{cid}.png'
    if repo_path.exists() or tmp_path.exists():
        if not tmp_path.exists() and repo_path.exists():
            tmp_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_bytes(repo_path.read_bytes())
        continue
    prompt = qp.build_sheet_prompt(cid, sc, ids)
    t = time.time()
    try:
        with torch.no_grad():
            img = pipe(prompt=prompt, width=SHEET_SIZE, height=SHEET_SIZE, num_inference_steps=SHEET_STEPS,
                       generator=torch.Generator('cuda').manual_seed(SEED_SHEET + SHEET_IDS.index(cid))).images[0]
        img.save(tmp_path, format='PNG')
        print(f'SAVED_SHEET {cid} ({time.time() - t:.1f}s)', flush=True)
    except Exception as e:
        print('ERR_SHEET', cid, repr(e)[:400], flush=True)
    gc.collect()
    torch.cuda.empty_cache()

avail = sorted(p.stem for p in SHEETS.glob('*.png') if p.stem in ids)
print('AVAILABLE_SHEETS', len(avail), flush=True)

# ---- 2. 全コマ生成（既存はスキップして再開可能） ----------------------------
keys = []
for pi, page in enumerate(sc['pages'], 1):
    for ki in range(1, len(page['panels']) + 1):
        keys.append((pi, ki))

t_all = time.time()
for pi, ki in keys:
    key = f'p{pi:02d}_k{ki:02d}'
    out = PANELS / f'{key}.png'
    raw = RAW / f'{key}.png'
    if out.exists():
        print('SKIP', key, flush=True)
        continue
    page = sc['pages'][pi - 1]
    rects = get_layout(page['layout'])
    panel = page['panels'][ki - 1]
    rect = rects[ki - 1]
    w, h = qp.pick_qwen_size(rect[2], rect[3])
    pd = qp.build_panel_prompt(sc, panel, ids, pr.get(key), available_sheets=avail)
    refs = [Image.open(SHEETS / f'{cid}.png').convert('RGB') for cid in pd['ref_ids']]
    t = time.time()
    try:
        with torch.no_grad():
            kwargs = dict(prompt=pd['prompt'], width=w, height=h, num_inference_steps=STEPS,
                          generator=torch.Generator('cuda').manual_seed(SEED_BASE + pi * 100 + ki))
            if refs:
                kwargs['image'] = refs
            img = pipe(**kwargs).images[0]
        img.save(raw, format='PNG')
        apply_manga_monochrome(raw, out_path=out, white_point=WP, gamma=GAMMA)
        print(f'SAVED {key} {img.size} refs={pd["ref_ids"]} ({time.time() - t:.1f}s, elapsed {(time.time() - t_all) / 60:.1f}m)', flush=True)
    except Exception as e:
        print('ERR', key, repr(e)[:400], flush=True)
    gc.collect()
    torch.cuda.empty_cache()
print('QWEN_GEN_DONE', VOL, flush=True)
