# -*- coding: utf-8 -*-
"""Google Colab 上で巻10〜14（漢紀）のコマ画像を順番に一括生成するバッチスクリプト。

事前に generate_panels_sdxl.ipynb の Cell 1〜4（Drive マウント・pip install・基本設定・
パイプライン読み込み）を実行したカーネルで `%run .../colab/run_han_batch.py` として実行する。
生成済みの panels/pXX_kYY.png はスキップするので、中断後の再開やピンポイント再生成も可能。
"""
import sys
import json
import time
import importlib
from pathlib import Path

from PIL import Image
import torch

# Cell 3/4 で定義済みの変数を利用（未定義なら標準パス）
MANGA_ROOT = Path(globals().get("MANGA_ROOT", "/content/drive/MyDrive/史書/資治通鑑/manga"))
ENGINE_DIR = Path(globals().get("ENGINE_DIR", MANGA_ROOT / "engine"))

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import layouts
import style_presets

importlib.reload(layouts)
importlib.reload(style_presets)
from layouts import get_layout, pick_sdxl_size
from style_presets import apply_manga_monochrome, build_panel_prompt, PROMPT_TOKEN_BUDGET
from character_refs import (
    load_registry as load_char_registry,
    choose_ip_adapter_input,
    lora_triggers_for_panel,
    inject_triggers_into_tags,
    activate_character_loras,
)

# ノートブック Cell 4 の Compel（既定 truncate_long_prompts=True）では 77 トークン以降の
# 場面指定・ネガティブが捨てられるため、長文プロンプトを全文使う Compel を作り直す。
from compel import Compel as _CompelLong, ReturnedEmbeddingsType as _ReturnedEmbeddingsType
compel_long = _CompelLong(
    tokenizer=[pipe.tokenizer, pipe.tokenizer_2],
    text_encoder=[pipe.text_encoder, pipe.text_encoder_2],
    returned_embeddings_type=_ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
    requires_pooled=[False, True],
    truncate_long_prompts=False,
    device="cuda",
)


def encode_long(text):
    cond, pooled = compel_long(text)
    return cond, pooled

# 巻10〜14。漢代の衣冠・曲裾深衣・進賢冠／通天冠を共通の style_ref として使う。
VOLS = [f"works/vol{n:02d}" for n in range(10, 15)]
STYLE_REF_PATH = MANGA_ROOT / "works" / "vol10" / "style_ref.png"
STYLE_REF_IMG = Image.open(STYLE_REF_PATH).convert("RGB")
CHAR_REGISTRY = load_char_registry(MANGA_ROOT)

TARGET_PAGES = None          # None: 全ページ / [1, 2]: 指定ページのみ
SKIP_EXISTING = True         # 生成済みの panels/pXX_kYY.png はスキップ
NUM_STEPS = 28
GUIDANCE_SCALE = 6.5
ENABLE_MONO_POST = True
IP_ADAPTER_CHAR_SCALE = 0.30
IP_ADAPTER_CHAR_MULTI_SCALE = 0.24
IP_ADAPTER_SCENERY_SCALE = 0.0
BASE_SEED = 520000

# CPU offload フックを外し、L4 の 23GB VRAM に全モデルを載せて高速化
# （OOM などで失敗する場合は False に戻すか、ノートブック Cell 4 を再実行してから再試行）
FULL_GPU = True
if FULL_GPU:
    try:
        pipe.remove_all_hooks()
    except Exception as e:
        print("remove_all_hooks warning:", e, flush=True)
    pipe.to("cuda")
    try:
        pipe.unet.to(memory_format=torch.channels_last)
        pipe.vae.to(memory_format=torch.channels_last)
    except Exception as e:
        print("channels_last warning:", e, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

pipe.set_ip_adapter_scale(IP_ADAPTER_CHAR_SCALE)
t_all = time.time()
generated = 0
skipped = 0

for vol_rel in VOLS:
    work_dir = MANGA_ROOT / vol_rel
    panels_dir = work_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    script_path = work_dir / "script.json"
    if not script_path.exists():
        print(f"[WARN] script missing: {script_path}", flush=True)
        continue
    script = json.loads(script_path.read_text(encoding="utf-8"))
    vol_num = int(script["work_id"].replace("vol", ""))
    vol_seed_base = BASE_SEED + vol_num * 10000
    print(f"===== START {script['work_id']} ({script['title']}) panels_dir={panels_dir} =====", flush=True)

    for page in script["pages"]:
        p_num = int(page["page"])
        if TARGET_PAGES is not None and p_num not in TARGET_PAGES:
            continue
        rects = get_layout(page["layout"])
        for k_idx, panel in enumerate(page["panels"], start=1):
            out_file = panels_dir / f"p{p_num:02d}_k{k_idx:02d}.png"
            if SKIP_EXISTING and out_file.exists():
                skipped += 1
                print(f"[SKIP] {script['work_id']} {out_file.name}", flush=True)
                continue
            _, _, pw, ph = rects[k_idx - 1]
            sdxl_w, sdxl_h = pick_sdxl_size(pw, ph)

            # キャラクター設定画（sheet.png）とLoRAがあれば自動で適用
            panel_for_gen = dict(panel)
            lora_ids, lora_triggers = lora_triggers_for_panel(panel_for_gen, CHAR_REGISTRY, MANGA_ROOT)
            if lora_triggers:
                panel_for_gen["sdxl_tags"] = inject_triggers_into_tags(str(panel_for_gen.get("sdxl_tags", "")), lora_triggers)
                cid_to_trigger = {cid: CHAR_REGISTRY.get(cid, {}).get("trigger", f"zztj_{cid}") for cid in lora_ids}
                activate_character_loras(pipe, cid_to_trigger, MANGA_ROOT)
            else:
                activate_character_loras(pipe, {}, MANGA_ROOT)

            ip_img, ip_scale, ref_cid = choose_ip_adapter_input(
                panel_for_gen, CHAR_REGISTRY, MANGA_ROOT, STYLE_REF_IMG,
                style_scale=IP_ADAPTER_CHAR_SCALE,
                char_scale=IP_ADAPTER_CHAR_SCALE,
                char_multi_scale=IP_ADAPTER_CHAR_MULTI_SCALE,
            )
            tags_str = str(panel_for_gen.get("sdxl_tags", ""))
            if ref_cid is None and "no humans" in tags_str:
                ip_scale = IP_ADAPTER_SCENERY_SCALE
            pipe.set_ip_adapter_scale(ip_scale)
            prompts = build_panel_prompt(script, panel_for_gen, tokenizers=[pipe.tokenizer, pipe.tokenizer_2], max_tokens=PROMPT_TOKEN_BUDGET)

            c1, p1 = encode_long(prompts["full_prompt"])
            nc1, np1 = encode_long(prompts["negative"])
            max_len = max(c1.shape[1], nc1.shape[1])
            if c1.shape[1] < max_len:
                c1 = torch.nn.functional.pad(c1, (0, 0, 0, max_len - c1.shape[1]))
            if nc1.shape[1] < max_len:
                nc1 = torch.nn.functional.pad(nc1, (0, 0, 0, max_len - nc1.shape[1]))
            seed = vol_seed_base + p_num * 100 + k_idx
            t0 = time.time()
            print(f"[GEN] {script['work_id']} {out_file.name} ({pw}x{ph} -> {sdxl_w}x{sdxl_h}) ip={ip_scale} ref={ref_cid} seed={seed}", flush=True)
            with torch.no_grad():
                img = pipe(
                    prompt_embeds=c1,
                    pooled_prompt_embeds=p1,
                    negative_prompt_embeds=nc1,
                    negative_pooled_prompt_embeds=np1,
                    ip_adapter_image=ip_img,
                    width=sdxl_w,
                    height=sdxl_h,
                    num_inference_steps=NUM_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    generator=torch.Generator(device="cuda").manual_seed(seed),
                ).images[0]
            img.resize((pw, ph), Image.LANCZOS).save(out_file, format="PNG")
            if ENABLE_MONO_POST:
                apply_manga_monochrome(out_file, black_point=0, white_point=216, gamma=0.80, keep_raw=False)
            generated += 1
            print(f"  -> saved {out_file.name} ({time.time() - t0:.1f}s, total {generated} generated, {skipped} skipped, elapsed {(time.time() - t_all)/60:.1f} min)", flush=True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"===== DONE {script['work_id']} elapsed {(time.time() - t_all)/60:.1f} min =====", flush=True)

print(f"ALL_HAN_VOLS_COMPLETE generated={generated} skipped={skipped} elapsed={(time.time() - t_all)/60:.1f} min", flush=True)
