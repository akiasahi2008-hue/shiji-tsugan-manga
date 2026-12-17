# -*- coding: utf-8 -*-
"""人物設定画 IP-Adapter の効果確認用テスト生成（出力は panels_ref_test/ へ）。"""
import json, time
from pathlib import Path
import sys

from PIL import Image
import torch

MANGA_ROOT = Path(globals().get("MANGA_ROOT", "/content/drive/MyDrive/史書/資治通鑑/manga"))
ENGINE_DIR = Path(globals().get("ENGINE_DIR", MANGA_ROOT / "engine"))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
from layouts import get_layout, pick_sdxl_size
from style_presets import build_panel_prompt, apply_manga_monochrome, PROMPT_TOKEN_BUDGET
from character_refs import (
    load_registry, choose_ip_adapter_input,
    lora_triggers_for_panel, inject_triggers_into_tags, activate_character_loras,
)

# テスト対象: Liu Bang が主役のコマ（巻10〜12）
TESTS = [
    (13, 5, 5),
]

STYLE_REF_IMG = Image.open(MANGA_ROOT / "works" / "vol10" / "style_ref.png").convert("RGB")
REG = load_registry(MANGA_ROOT)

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
out_dir = MANGA_ROOT / "works" / "vol10" / "panels_ref_test"
out_dir.mkdir(parents=True, exist_ok=True)
for vol, pnum, kidx in TESTS:
    s = json.loads((MANGA_ROOT / "works" / f"vol{vol:02d}" / "script.json").read_text(encoding="utf-8"))
    page = next(p for p in s["pages"] if int(p["page"]) == pnum)
    panel = page["panels"][kidx - 1]
    _, _, pw, ph = get_layout(page["layout"])[kidx - 1]
    w, h = pick_sdxl_size(pw, ph)
    panel_for_gen = dict(panel)
    lora_ids, lora_triggers = lora_triggers_for_panel(panel_for_gen, REG, MANGA_ROOT)
    if lora_triggers:
        panel_for_gen["sdxl_tags"] = inject_triggers_into_tags(str(panel_for_gen.get("sdxl_tags", "")), lora_triggers)
        activate_character_loras(pipe, {cid: REG.get(cid, {}).get("trigger", f"zztj_{cid}") for cid in lora_ids}, MANGA_ROOT)
    else:
        activate_character_loras(pipe, {}, MANGA_ROOT)
    ip_img, ip_scale, ref_cid = choose_ip_adapter_input(panel_for_gen, REG, MANGA_ROOT, STYLE_REF_IMG, style_scale=0.45, char_scale=0.30, char_multi_scale=0.24)
    pipe.set_ip_adapter_scale(ip_scale)
    prompts = build_panel_prompt(s, panel_for_gen, tokenizers=[pipe.tokenizer, pipe.tokenizer_2], max_tokens=PROMPT_TOKEN_BUDGET)
    c1, p1 = compel_long(prompts["full_prompt"])
    nc1, np1 = compel_long(prompts["negative"])
    m = max(c1.shape[1], nc1.shape[1])
    if c1.shape[1] < m: c1 = torch.nn.functional.pad(c1, (0,0,0,m-c1.shape[1]))
    if nc1.shape[1] < m: nc1 = torch.nn.functional.pad(nc1, (0,0,0,m-nc1.shape[1]))
    seed = 520000 + 10*10000 + pnum*100 + kidx
    out = out_dir / f"ref_v{vol:02d}_p{pnum:02d}_k{kidx:02d}.png"
    print(f"[REFTEST] vol{vol} p{pnum:02d}_k{kidx:02d} ref={ref_cid} ip={ip_scale} lora={lora_triggers}", flush=True)
    with torch.no_grad():
        img = pipe(
            prompt_embeds=c1, pooled_prompt_embeds=p1,
            negative_prompt_embeds=nc1, negative_pooled_prompt_embeds=np1,
            ip_adapter_image=ip_img,
            width=w, height=h,
            num_inference_steps=28, guidance_scale=6.5,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        ).images[0]
    img.resize((pw, ph), Image.LANCZOS).save(out, format="PNG")
    apply_manga_monochrome(out, black_point=0, white_point=216, gamma=0.80, keep_raw=False)
    print("  saved", out.name, flush=True)
print("REFTEST_DONE", flush=True)
