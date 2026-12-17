# -*- coding: utf-8 -*-
"""巻1〜14の全コマを、人物設定画＋キャラクターLoRA＋時代別style_refで再生成する。

Colab で generate_panels_sdxl.ipynb の Cell 1〜4 実行後に実行:
  exec(open('/content/drive/MyDrive/史書/資治通鑑/manga/colab/regenerate_all_volumes.py', encoding='utf-8').read(), globals())

各巻の開始時に既存の panels/p*_k*.png を削除し、新しい条件で全コマ生成し直す。
途中で切れた場合は、再実行すると生成済みコマ（存在するファイル）はスキップして続きから再開する。
"""
import json
import time
from pathlib import Path
import sys

from PIL import Image
import torch

MANGA_ROOT = Path(globals().get("MANGA_ROOT", "/content/drive/MyDrive/史書/資治通鑑/manga"))
ENGINE_DIR = Path(globals().get("ENGINE_DIR", MANGA_ROOT / "engine"))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
from layouts import get_layout, pick_sdxl_size
from style_presets import build_panel_prompt, apply_manga_monochrome, PROMPT_TOKEN_BUDGET, count_clip_tokens
from character_refs import (
    load_registry,
    choose_ip_adapter_input,
    lora_triggers_for_panel,
    inject_triggers_into_tags,
    activate_character_loras,
)

START_VOL = int(globals().get("REGEN_START_OVERRIDE", 1))
END_VOL = int(globals().get("REGEN_END_OVERRIDE", 14))
NUM_STEPS = int(globals().get("REGEN_STEPS_OVERRIDE", 20))
# 1プロンプトの内容トークン上限（150 = CLIP 75×2チャンク。Compel truncate_long_prompts=False で全チャンクをUNetへ渡す）
TOKEN_BUDGET = int(globals().get("PROMPT_TOKEN_BUDGET_OVERRIDE", PROMPT_TOKEN_BUDGET))
GUIDANCE_SCALE = 6.5
BASE_SEED = 910000
STYLE_IP_SCALE = 0.45
CHAR_IP_SCALE = 0.30
CHAR_MULTI_IP_SCALE = 0.24
PROGRESS_PATH = MANGA_ROOT / "colab" / ".regen_progress.json"
try:
    DONE_KEYS = set(json.loads(PROGRESS_PATH.read_text(encoding="utf-8")))
except Exception:
    DONE_KEYS = set()


def _save_progress():
    PROGRESS_PATH.write_text(json.dumps(sorted(DONE_KEYS), ensure_ascii=False, indent=1), encoding="utf-8")

# フルGPU化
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

registry = load_registry(MANGA_ROOT)
print(f"REGEN_START vols={START_VOL}-{END_VOL} steps={NUM_STEPS} registry={len(registry)}", flush=True)
t_all = time.time()
total_new = 0
for vol_num in range(START_VOL, END_VOL + 1):
    vol = f"vol{vol_num:02d}"
    work_dir = MANGA_ROOT / "works" / vol
    script_path = work_dir / "script.json"
    panels_dir = work_dir / "panels"
    style_path = work_dir / "style_ref.png"
    if not script_path.is_file() or not style_path.is_file():
        print(f"[SKIP] missing script/style {vol}", flush=True)
        continue
    script = json.loads(script_path.read_text(encoding="utf-8"))
    style_img = Image.open(style_path).convert("RGB")
    panels_dir.mkdir(parents=True, exist_ok=True)

    # この巻の全キーが進捗に記録済みならスキップ（再開時用）
    vol_keys = [f"{vol}:p{int(pg['page']):02d}_k{k:02d}" for pg in script["pages"] for k in range(1, len(pg["panels"]) + 1)]
    total_expected = len(vol_keys)
    if all(k in DONE_KEYS for k in vol_keys) and all((panels_dir / f"{k.split(':')[1]}.png").exists() for k in vol_keys):
        print(f"[SKIP_VOL_DONE] {vol} ({total_expected} panels)", flush=True)
        continue
    # 旧方式で生成された既存コマ、および未完了ページのコマを削除
    for old in list(panels_dir.glob("p??_k??.png")):
        key = f"{vol}:{old.stem}"
        if key not in DONE_KEYS:
            try:
                old.unlink()
            except Exception:
                pass

    vol_t0 = time.time()
    vol_new = 0
    for page in script["pages"]:
        p_num = int(page["page"])
        rects = get_layout(page["layout"])
        page_changed = False
        for k_idx, panel in enumerate(page["panels"], start=1):
            out_file = panels_dir / f"p{p_num:02d}_k{k_idx:02d}.png"
            panel_key = f"{vol}:{out_file.stem}"
            if panel_key in DONE_KEYS and out_file.exists():
                continue
            _, _, pw, ph = rects[k_idx - 1]
            sdxl_w, sdxl_h = pick_sdxl_size(pw, ph)

            panel_for_gen = dict(panel)
            lora_ids, lora_triggers = lora_triggers_for_panel(panel_for_gen, registry, MANGA_ROOT)
            if lora_triggers:
                panel_for_gen["sdxl_tags"] = inject_triggers_into_tags(str(panel_for_gen.get("sdxl_tags", "")), lora_triggers)
                cid_to_trigger = {cid: registry.get(cid, {}).get("trigger", f"zztj_{cid}") for cid in lora_ids}
                activate_character_loras(pipe, cid_to_trigger, MANGA_ROOT)
            else:
                activate_character_loras(pipe, {}, MANGA_ROOT)

            ip_img, ip_scale, ref_cid = choose_ip_adapter_input(
                panel_for_gen, registry, MANGA_ROOT, style_img,
                style_scale=STYLE_IP_SCALE,
                char_scale=CHAR_IP_SCALE,
                char_multi_scale=CHAR_MULTI_IP_SCALE,
            )
            tags_str = str(panel_for_gen.get("sdxl_tags", ""))
            if ref_cid is None and "no humans" in tags_str:
                ip_scale = 0.0
            pipe.set_ip_adapter_scale(ip_scale)
            prompts = build_panel_prompt(script, panel_for_gen, tokenizers=[pipe.tokenizer, pipe.tokenizer_2], max_tokens=TOKEN_BUDGET)
            pos_tok = count_clip_tokens(prompts["full_prompt"], [pipe.tokenizer, pipe.tokenizer_2])
            neg_tok = count_clip_tokens(prompts["negative"], [pipe.tokenizer, pipe.tokenizer_2])

            c1, p1 = compel_long(prompts["full_prompt"])
            nc1, np1 = compel_long(prompts["negative"])
            max_len = max(c1.shape[1], nc1.shape[1])
            if c1.shape[1] < max_len:
                c1 = torch.nn.functional.pad(c1, (0, 0, 0, max_len - c1.shape[1]))
            if nc1.shape[1] < max_len:
                nc1 = torch.nn.functional.pad(nc1, (0, 0, 0, max_len - nc1.shape[1]))
            seed = BASE_SEED + vol_num * 10000 + p_num * 100 + k_idx
            t0 = time.time()
            print(f"[REGEN] {vol} p{p_num:02d}_k{k_idx:02d} ({pw}x{ph}->{sdxl_w}x{sdxl_h}) ref={ref_cid} ip={ip_scale} lora={lora_triggers} tok={pos_tok}/{neg_tok} seed={seed}", flush=True)
            with torch.no_grad():
                img = pipe(
                    prompt_embeds=c1, pooled_prompt_embeds=p1,
                    negative_prompt_embeds=nc1, negative_pooled_prompt_embeds=np1,
                    ip_adapter_image=ip_img,
                    width=sdxl_w, height=sdxl_h,
                    num_inference_steps=NUM_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    generator=torch.Generator(device="cuda").manual_seed(seed),
                ).images[0]
            img.resize((pw, ph), Image.LANCZOS).save(out_file, format="PNG")
            apply_manga_monochrome(out_file, black_point=0, white_point=216, gamma=0.80, keep_raw=False)
            DONE_KEYS.add(panel_key)
            page_changed = True
            vol_new += 1
            total_new += 1
            print(f"  -> saved {out_file.name} ({time.time()-t0:.1f}s, vol_new={vol_new}/{total_expected}, elapsed={(time.time()-t_all)/60:.1f}min)", flush=True)
        if page_changed:
            _save_progress()
    torch.cuda.empty_cache()
    print(f"===== VOL_DONE {vol} new={vol_new}/{total_expected} took={(time.time()-vol_t0)/60:.1f}min total_elapsed={(time.time()-t_all)/60:.1f}min =====", flush=True)
print(f"ALL_REGENERATION_DONE new={total_new} elapsed={(time.time()-t_all)/60:.1f}min", flush=True)
