# -*- coding: utf-8 -*-
"""Google Colab 上で指定コマだけを再生成（ピンポイントリテイク）する。

`colab/retake_requests.json`（リクエスト配列）を読み、各要素について
  {"vol": 10, "page": 7, "panel": 2, "seed_offset": 101, "tags": "...", "tags_replace": ["old", "new"]}
のとおりに再生成する。既存の panels/pXX_kYY.png は panels/backup/ に退避する。
"""
import sys, json, time, shutil
from pathlib import Path
from PIL import Image
import torch

MANGA_ROOT = Path(globals().get("MANGA_ROOT", "/content/drive/MyDrive/史書/資治通鑑/manga"))
ENGINE_DIR = Path(globals().get("ENGINE_DIR", MANGA_ROOT / "engine"))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
from layouts import get_layout, pick_sdxl_size
from style_presets import build_panel_prompt, apply_manga_monochrome, PROMPT_TOKEN_BUDGET
from character_refs import (
    load_registry as load_char_registry,
    choose_ip_adapter_input,
    lora_triggers_for_panel,
    inject_triggers_into_tags,
    activate_character_loras,
)

STYLE_REF_PATH = MANGA_ROOT / "works" / "vol10" / "style_ref.png"
STYLE_REF_IMG = Image.open(STYLE_REF_PATH).convert("RGB")
CHAR_REGISTRY = load_char_registry(MANGA_ROOT)
REQUESTS_PATH = MANGA_ROOT / "colab" / "retake_requests.json"
BASE_SEED = 520000
NUM_STEPS = 28
GUIDANCE_SCALE = 6.5

# CPU offload を外して GPU 常駐（すでに外れていれば no-op）
if globals().get("FULL_GPU", True):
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

requests = json.loads(REQUESTS_PATH.read_text(encoding="utf-8"))
print(f"RETAKE_REQUESTS {len(requests)}", flush=True)
# ノートブック Cell 4 の Compel は truncate_long_prompts=True で生成され、
# 77トークン以降の場面指定・ネガティブが捨てられる。長文プロンプトを全文使う Compel を作り直す。
from compel import Compel as _CompelLong, ReturnedEmbeddingsType as _ReturnedEmbeddingsType
compel_long = _CompelLong(
    tokenizer=[pipe.tokenizer, pipe.tokenizer_2],
    text_encoder=[pipe.text_encoder, pipe.text_encoder_2],
    returned_embeddings_type=_ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
    requires_pooled=[False, True],
    truncate_long_prompts=False,
    device="cuda",
)
print("compel_long ready (chunk length support)", flush=True)
for req in requests:
    vol = int(req["vol"]); pnum = int(req["page"]); kidx = int(req["panel"])
    work_dir = MANGA_ROOT / "works" / f"vol{vol:02d}"
    panels_dir = work_dir / "panels"
    script = json.loads((work_dir / "script.json").read_text(encoding="utf-8"))
    page = next(p for p in script["pages"] if int(p["page"]) == pnum)
    panel = page["panels"][kidx - 1]
    if "tags" in req:
        panel["sdxl_tags"] = req["tags"]
    for old, new in req.get("tags_replace", []):
        panel["sdxl_tags"] = panel["sdxl_tags"].replace(old, new)
    if "neg_extra_append" in req:
        panel["neg_extra"] = panel.get("neg_extra", "") + ", " + req["neg_extra_append"]
    lora_ids, lora_triggers = lora_triggers_for_panel(panel, CHAR_REGISTRY, MANGA_ROOT)
    if lora_triggers:
        panel["sdxl_tags"] = inject_triggers_into_tags(str(panel.get("sdxl_tags", "")), lora_triggers)
        cid_to_trigger = {cid: CHAR_REGISTRY.get(cid, {}).get("trigger", f"zztj_{cid}") for cid in lora_ids}
        activate_character_loras(pipe, cid_to_trigger, MANGA_ROOT)
    else:
        activate_character_loras(pipe, {}, MANGA_ROOT)
    _, _, pw, ph = get_layout(page["layout"])[kidx - 1]
    sdxl_w, sdxl_h = pick_sdxl_size(pw, ph)
    ip_img, ip_scale, ref_cid = choose_ip_adapter_input(
        panel, CHAR_REGISTRY, MANGA_ROOT, STYLE_REF_IMG,
        style_scale=0.45, char_scale=0.30, char_multi_scale=0.24,
    )
    tags_str = str(panel.get("sdxl_tags", ""))
    if ref_cid is None and "no humans" in tags_str:
        ip_scale = 0.0
    pipe.set_ip_adapter_scale(ip_scale)
    prompts = build_panel_prompt(script, panel, tokenizers=[pipe.tokenizer, pipe.tokenizer_2], max_tokens=PROMPT_TOKEN_BUDGET)
    c1, p1 = compel_long(prompts["full_prompt"])
    nc1, np1 = compel_long(prompts["negative"])
    print(f"  shapes pos={tuple(c1.shape)} neg={tuple(nc1.shape)}", flush=True)
    max_len = max(c1.shape[1], nc1.shape[1])
    if c1.shape[1] < max_len:
        c1 = torch.nn.functional.pad(c1, (0, 0, 0, max_len - c1.shape[1]))
    if nc1.shape[1] < max_len:
        nc1 = torch.nn.functional.pad(nc1, (0, 0, 0, max_len - nc1.shape[1]))
    print(f"  padded pos={tuple(c1.shape)} neg={tuple(nc1.shape)}", flush=True)
    seed = BASE_SEED + vol * 10000 + pnum * 100 + kidx + int(req.get("seed_offset", 101))
    out_file = panels_dir / f"p{pnum:02d}_k{kidx:02d}.png"
    backup_dir = panels_dir / "backup"
    backup_dir.mkdir(exist_ok=True)
    if out_file.exists():
        shutil.copy2(out_file, backup_dir / f"{out_file.stem}_before_retake.png")
    t0 = time.time()
    print(f"[RETAKE] vol{vol:02d} {out_file.name} seed={seed} ip={ip_scale} ref={ref_cid}", flush=True)
    with torch.no_grad():
        img = pipe(
            prompt_embeds=c1, pooled_prompt_embeds=p1,
            negative_prompt_embeds=nc1, negative_pooled_prompt_embeds=np1,
            ip_adapter_image=ip_img,
            width=sdxl_w, height=sdxl_h,
            num_inference_steps=NUM_STEPS, guidance_scale=GUIDANCE_SCALE,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        ).images[0]
    img.resize((pw, ph), Image.LANCZOS).save(out_file, format="PNG")
    apply_manga_monochrome(out_file, black_point=0, white_point=216, gamma=0.80, keep_raw=False)
    print(f"  -> saved {out_file.name} ({time.time()-t0:.1f}s)", flush=True)
print("RETAKE_DONE", flush=True)
