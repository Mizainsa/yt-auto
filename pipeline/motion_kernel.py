# Body of the Kaggle GPU job that makes the channel's scenes move (pipeline/motion.py puts JOBS, SIZE, FRAMES and
# BUDGET in front of it and pushes it to Kaggle's free T4 x2).
# Model (owner, 2026-12-21: «جرب... الى ان تستقر على الافضل مع بدلاء»): Wan2.2-I2V-A14B (Apache-2.0) as 4-bit GGUF
# experts (QuantStack) with the LightX2V 4-step Lightning LoRA, text encoder on the second card. Probe run
# 50749783148: the doodle Sultan kept his cap, headset, hoodie and controller and talked; 258 s for a 49-frame
# 640x352 clip, 11.5 GB on one T4.
# Writes /kaggle/working/scene_NN.mp4 for each scene done in time, and done.json.
import base64, gc, io, json, os, subprocess, sys, time, traceback
T0 = time.time()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers", "accelerate", "ftfy",
                "gguf", "peft", "imageio", "imageio-ffmpeg"], check=False)
import numpy as np
import torch
from PIL import Image
OUT = "/kaggle/working"
state = {"done": [], "failed": {}, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}


def save():
    state["secs"] = round(time.time() - T0)
    json.dump(state, open(os.path.join(OUT, "done.json"), "w"), indent=1)


BASE = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
GG = "https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/blob/main/{0}Noise/Wan2.2-I2V-A14B-{0}Noise-Q4_K_M.gguf"
LORA = "lightx2v/Wan2.2-Lightning"
LDIR = "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/"
HGT, WID = SIZE
try:
    from transformers import AutoTokenizer, UMT5EncoderModel
    tok = AutoTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    te = UMT5EncoderModel.from_pretrained(BASE, subfolder="text_encoder", torch_dtype=torch.float16).to("cuda:1")
    embeds = {}
    for job in JOBS:
        x = tok([job["prompt"]], padding="max_length", max_length=512, truncation=True, add_special_tokens=True,
                return_attention_mask=True, return_tensors="pt")
        n = int(x.attention_mask.sum())
        with torch.no_grad():
            h = te(x.input_ids.to("cuda:1"), x.attention_mask.to("cuda:1")).last_hidden_state
        e = torch.zeros_like(h)
        e[:, :n] = h[:, :n]
        embeds[job["i"]] = e.to("cuda:0", torch.float16)
    del te, h
    gc.collect()
    torch.cuda.empty_cache()
    state["encoded_s"] = round(time.time() - T0)
    save()
    from diffusers import AutoencoderKLWan, GGUFQuantizationConfig, WanImageToVideoPipeline, WanTransformer3DModel
    from diffusers.utils import export_to_video
    q = GGUFQuantizationConfig(compute_dtype=torch.float16)
    hi = WanTransformer3DModel.from_single_file(GG.format("High"), quantization_config=q, config=BASE,
                                                subfolder="transformer", torch_dtype=torch.float16)
    lo = WanTransformer3DModel.from_single_file(GG.format("Low"), quantization_config=q, config=BASE,
                                                subfolder="transformer_2", torch_dtype=torch.float16)
    vae = AutoencoderKLWan.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(BASE, transformer=hi, transformer_2=lo, vae=vae, text_encoder=None,
                                                   tokenizer=None, torch_dtype=torch.float16)
    pipe.load_lora_weights(LORA, weight_name=LDIR + "high_noise_model.safetensors", adapter_name="light_hi")
    pipe.load_lora_weights(LORA, weight_name=LDIR + "low_noise_model.safetensors", adapter_name="light_lo",
                           load_into_transformer_2=True)
    pipe.enable_model_cpu_offload(gpu_id=0)
    pipe.vae.enable_tiling()
    state["loaded_s"] = round(time.time() - T0)
    save()
    per = None
    for job in JOBS:
        i = job["i"]
        if per and time.time() - T0 + per > BUDGET:       # stop in time: the clips made so far are kept
            state["failed"][str(i)] = "time budget"
            continue
        t = time.time()
        try:
            img = Image.open(io.BytesIO(base64.b64decode(job["img"]))).convert("RGB").resize((WID, HGT))
            frames = pipe(image=img, prompt_embeds=embeds[i], height=HGT, width=WID, num_frames=FRAMES,
                          guidance_scale=1.0, guidance_scale_2=1.0, num_inference_steps=4,
                          generator=torch.Generator("cuda:0").manual_seed(1000 + i), output_type="np").frames[0]
            if np.isnan(frames).any() or float(np.nanmean(frames)) < 0.05:
                raise RuntimeError("blank or broken frames")
            export_to_video(frames, os.path.join(OUT, f"scene_{i:02d}.mp4"), fps=16)
            state["done"].append(i)
        except Exception:
            state["failed"][str(i)] = traceback.format_exc()[-600:]
        per = time.time() - t if per is None else max(per, time.time() - t)
        torch.cuda.empty_cache()
        save()
except Exception:
    state["fatal"] = traceback.format_exc()[-1500:]
save()
