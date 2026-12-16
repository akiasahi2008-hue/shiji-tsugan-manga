# -*- coding: utf-8 -*-
"""キャラクターLoRAを Google Colab（L4 / T4 High-RAM 推奨）で学習する軽量スクリプト。

前提:
  - generate_panels_sdxl.ipynb の Cell 1〜4 実行済み（pipe / MANGA_ROOT が利用可能）
  - characters/<id>/sheet.png と characters/<id>/train/varNN.png（.txt キャプション任意）が存在
  - 実行: exec(open('.../colab/train_character_lora.py', encoding='utf-8').read(), globals())
       個別指定: LORA_TARGETS_OVERRIDE = ['liu_bang'] を先にセット
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

MANGA_ROOT = Path(globals().get("MANGA_ROOT", "/content/drive/MyDrive/史書/資治通鑑/manga"))
ENGINE_DIR = Path(globals().get("ENGINE_DIR", MANGA_ROOT / "engine"))
MODEL_ID = globals().get("MODEL_ID", "cagliostrolab/animagine-xl-3.1")

# === 学習設定 ===
RESOLUTION = globals().get("LORA_RES_OVERRIDE", 768)
MAX_STEPS = globals().get("LORA_STEPS_OVERRIDE", 220)
LEARNING_RATE = globals().get("LORA_LR_OVERRIDE", 1.0e-4)
RANK = globals().get("LORA_RANK_OVERRIDE", 16)
LORA_ALPHA = RANK
SEED = 20261216
TARGET_MODULES = ["to_q", "to_k", "to_v", "to_out.0"]


def load_registry():
    p = MANGA_ROOT / "characters" / "registry.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def find_target_ids(registry):
    override = globals().get("LORA_TARGETS_OVERRIDE")
    if override:
        return list(override)
    out = []
    for cid, info in registry.items():
        d = (MANGA_ROOT / f"characters/{cid}/train")
        if d.is_dir() and list(d.glob("var*.png")):
            out.append(cid)
    return out


def build_dataset(cid, info):
    base = MANGA_ROOT / f"characters/{cid}"
    trigger = info.get("trigger", f"zztj_{cid}")
    appearance = str(info.get("appearance_en", cid))
    costume = str(info.get("costume_lock_en", ""))
    full_app = f"{appearance}, {costume}" if costume and costume.lower() not in appearance.lower() else appearance
    items = []
    sheet = base / "sheet.png"
    if sheet.is_file():
        items.append((sheet, f"{trigger}, {full_app}, portrait, neutral expression"))
    train_dir = base / "train"
    for img_path in sorted(train_dir.glob("var*.png")):
        cap_path = img_path.with_suffix(".txt")
        if cap_path.is_file():
            cap = cap_path.read_text(encoding="utf-8").strip()
        else:
            cap = f"{trigger}, {full_app}, character portrait"
        if trigger not in cap:
            cap = f"{trigger}, {cap}"
        items.append((img_path, cap))
    return items


def main():
    registry = load_registry()
    target_ids = find_target_ids(registry)
    if not target_ids:
        print("NO_TARGETS: set LORA_TARGETS_OVERRIDE or create characters/<id>/train/var*.png", flush=True)
        return

    # フルGPU化（cell 4 の CPU offload を外す）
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
    for comp in ("text_encoder", "text_encoder_2", "vae"):
        mod = getattr(pipe, comp, None)
        if mod is not None:
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

    # LoRA学習中は UNet の IP-Adapter 入力を不要にするため一時的に外す（最後に再ロード）
    try:
        if getattr(pipe.unet.config, "encoder_hid_dim_type", None) == "ip_image_proj":
            pipe.unload_ip_adapter()
            print("IP-Adapter temporarily unloaded for LoRA training", flush=True)
    except Exception as e:
        print("unload_ip_adapter warning:", e, flush=True)

    from peft import LoraConfig, get_peft_model
    from peft.utils import get_peft_model_state_dict
    from diffusers import DDPMScheduler, UNet2DConditionModel

    device = torch.device("cuda")
    scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_schedule="scaled_linear",
        beta_start=0.00085,
        beta_end=0.012,
        prediction_type="epsilon",
    )
    alphas_cumprod = scheduler.alphas_cumprod.to(device)

    def encode_image(path: Path):
        img = Image.open(path).convert("RGB")
        img = ImageOps.fit(img, (RESOLUTION, RESOLUTION), method=Image.LANCZOS)
        arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float16)
        with torch.no_grad():
            lat = pipe.vae.encode(t).latent_dist.mode() * pipe.vae.config.scaling_factor
        return lat.to(dtype=torch.float16)

    def encode_text(text: str):
        tok1 = pipe.tokenizer(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        tok2 = pipe.tokenizer_2(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        with torch.no_grad():
            e1 = pipe.text_encoder(tok1.input_ids.to(device), output_hidden_states=True)
            e2 = pipe.text_encoder_2(tok2.input_ids.to(device), output_hidden_states=True)
            embeds = torch.cat([e1.hidden_states[-2], e2.hidden_states[-2]], dim=-1).to(device=device, dtype=torch.float16)
            pooled = e1[0] if False else e2[0]
            pooled = pooled.to(device=device, dtype=torch.float16)
        return embeds, pooled

    def unload_unet(model):
        try:
            return model.unload()
        except Exception:
            base = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet", torch_dtype=torch.float16)
            return base.to(device)

    t_all = time.time()
    for cid in target_ids:
        info = registry.get(cid, {})
        items = build_dataset(cid, info)
        if len(items) < 2:
            print(f"[SKIP] {cid}: not enough images ({len(items)})", flush=True)
            continue
        base_dir = MANGA_ROOT / f"characters/{cid}"
        out_path = base_dir / "lora.safetensors"
        print(f"===== LORA {cid}: {len(items)} images, steps={MAX_STEPS}, res={RESOLUTION}, rank={RANK} =====", flush=True)
        torch.manual_seed(SEED)
        latents_list, embeds_list, pooled_list = [], [], []
        for img_path, cap in items:
            try:
                latents_list.append(encode_image(img_path))
                emb, pooled = encode_text(cap)
                embeds_list.append(emb)
                pooled_list.append(pooled)
            except Exception as e:
                print("dataset encode error", img_path, e, flush=True)
        if not latents_list:
            print("no encoded items", flush=True)
            continue

        # LoRA UNet
        lora_cfg = LoraConfig(
            r=RANK,
            lora_alpha=LORA_ALPHA,
            init_lora_weights="gaussian",
            target_modules=TARGET_MODULES,
            lora_dropout=0.0,
            bias="none",
        )
        pipe.unet.requires_grad_(False)
        pipe.unet.enable_gradient_checkpointing()
        unet_lora = get_peft_model(pipe.unet, lora_cfg)
        trainable = [p for p in unet_lora.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in trainable)
        print(f"trainable params: {n_train/1e6:.2f}M", flush=True)
        optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0.01, betas=(0.9, 0.999))
        scheduler_lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, MAX_STEPS), eta_min=LEARNING_RATE * 0.1)
        unet_lora.train()
        time_ids = torch.tensor([[RESOLUTION, RESOLUTION, 0, 0, RESOLUTION, RESOLUTION]], device=device, dtype=torch.float16)
        t0 = time.time()
        for step in range(1, MAX_STEPS + 1):
            idx = int(torch.randint(0, len(latents_list), (1,)).item())
            latents = latents_list[idx]
            prompt_embeds = embeds_list[idx]
            pooled = pooled_list[idx]
            noise = torch.randn_like(latents)
            t_int = int(torch.randint(0, 1000, (1,)).item())
            ab = alphas_cumprod[t_int].to(dtype=torch.float16)
            noisy = (ab.sqrt() * latents + (1 - ab).sqrt() * noise).to(dtype=torch.float16)
            t_tensor = torch.tensor([t_int], device=device, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                pred = unet_lora(
                    noisy,
                    t_tensor,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
                ).sample
                loss = F.mse_loss(pred.float(), noise.float(), reduction="mean")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler_lr.step()
            if step == 1 or step % 20 == 0 or step == MAX_STEPS:
                print(f"[STEP {step}/{MAX_STEPS}] loss={loss.item():.4f} elapsed={time.time()-t0:.1f}s", flush=True)

        # PEFT -> diffusers 形式（unet.base_model.model.* を unet.* へ正規化）で保存
        try:
            from diffusers.utils import convert_state_dict_to_diffusers
            raw_state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet_lora))
        except Exception as e:
            print("convert_state_dict_to_diffusers fallback:", e, flush=True)
            raw_state = get_peft_model_state_dict(unet_lora)
        cleaned = {}
        for k, v in raw_state.items():
            nk = k
            if nk.startswith("unet.base_model.model."):
                nk = "unet." + nk[len("unet.base_model.model."):]
            elif nk.startswith("base_model.model."):
                nk = "unet." + nk[len("base_model.model."):]
            elif not nk.startswith("unet."):
                nk = "unet." + nk
            cleaned[nk] = v.to(dtype=torch.float16) if torch.is_tensor(v) else v
        print("lora keys sample:", list(cleaned.keys())[:2], "count=", len(cleaned), flush=True)
        base_dir.mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file
        save_file(cleaned, str(out_path))
        print(f"[SAVED] {out_path} ({out_path.stat().st_size/1048576:.1f} MB)" if out_path.exists() else "[SAVED?] file missing", flush=True)

        # UNet をベースへ戻す
        try:
            pipe.unet = unload_unet(unet_lora)
        except Exception as e:
            print("unload warning:", e, flush=True)
        torch.cuda.empty_cache()
    # 学習後、生成用に IP-Adapter を再ロード
    try:
        pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.safetensors",
        )
        print("IP-Adapter reloaded", flush=True)
    except Exception as e:
        print("IP-Adapter reload warning:", e, flush=True)
    print(f"LORA_TRAIN_DONE elapsed={(time.time()-t_all)/60:.1f} min", flush=True)


main()
