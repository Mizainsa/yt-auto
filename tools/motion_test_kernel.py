# Body of a Kaggle GPU job (free T4 x2) for the motion quality test (owner, 2026-12-21: «اريد نفس الجودة... مفتوحه
# المصدر مجانية»). tools/motion_test.py puts JOBS and BUDGET in front of it.
# Model: Wan2.2-I2V-A14B (Apache-2.0) as 4-bit GGUF experts (QuantStack) with the LightX2V 4-step Lightning LoRA,
# the text encoder on the second card. Each clip tries the reel's own size first (720x1280, 81 frames = 5 s at
# 16 fps) and steps down only when the card runs out of memory.
# Writes /kaggle/working/clip_NN.mp4 for each clip made and done.json (sizes, seconds, peak memory, errors).
import base64, gc, io, json, os, subprocess, sys, time, traceback
T0 = time.time()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers", "accelerate", "ftfy",
                "gguf", "peft", "imageio", "imageio-ffmpeg", "spandrel"], check=False)
import numpy as np
import torch
from PIL import Image
OUT = "/kaggle/working"
# run 50890400572: 720x1280x81 on a T4 took ~18 min a step (72 min a 5 s clip) and the machine ran out of memory at
# the last step, so the clip is made at 480x832 and Real-ESRGAN (animevideov3, on the second card) brings it to
# 1080x1920
TRIES = [(832, 480, 81), (832, 480, 49)]      # height, width, frames
UPSCALER = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"
state = {"clips": {}, "failed": {}, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}


def save():
    state["secs"] = round(time.time() - T0)
    json.dump(state, open(os.path.join(OUT, "done.json"), "w"), indent=1)


BASE = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
GG = "https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/blob/main/{0}Noise/Wan2.2-I2V-A14B-{0}Noise-Q4_K_M.gguf"
LORA = "lightx2v/Wan2.2-Lightning"
LDIR = "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/"
NEG = ("blurry, low quality, distorted face, extra fingers, deformed hands, flicker, jitter, static, frozen, "
       "morphing, changing face, text, watermark")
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

    def build(quant, offload):
        """The pipeline with 4-bit or 3-bit experts. offload: "group" keeps the weights in the machine's memory and
        moves one transformer block at a time to the card (run 50878418712: accelerate's layer-by-layer offload
        cannot move GGUF weights); "model" moves a whole expert (run 50855501409: out of memory at every size)."""
        q = GGUFQuantizationConfig(compute_dtype=torch.float16)
        hi = WanTransformer3DModel.from_single_file(GG.replace("Q4_K_M", quant).format("High"), quantization_config=q,
                                                    config=BASE, subfolder="transformer", torch_dtype=torch.float16)
        lo = WanTransformer3DModel.from_single_file(GG.replace("Q4_K_M", quant).format("Low"), quantization_config=q,
                                                    config=BASE, subfolder="transformer_2", torch_dtype=torch.float16)
        vae = AutoencoderKLWan.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.float32)
        p = WanImageToVideoPipeline.from_pretrained(BASE, transformer=hi, transformer_2=lo, vae=vae,
                                                    text_encoder=None, tokenizer=None, torch_dtype=torch.float16)
        p.load_lora_weights(LORA, weight_name=LDIR + "high_noise_model.safetensors", adapter_name="light_hi")
        p.load_lora_weights(LORA, weight_name=LDIR + "low_noise_model.safetensors", adapter_name="light_lo",
                            load_into_transformer_2=True)
        if offload == "group":
            for t in (p.transformer, p.transformer_2):
                t.enable_group_offload(onload_device=torch.device("cuda:0"), offload_device=torch.device("cpu"),
                                       offload_type="block_level", num_blocks_per_group=1)
            p.vae.to("cuda:0")
            type(p)._execution_device = property(lambda self: torch.device("cuda:0"))
        else:
            p.enable_model_cpu_offload(gpu_id=0)
        p.vae.enable_tiling()
        return p

    def upscale(frames, path):
        """frames (F, H, W, 3) in 0..1 -> a 1080x1920 16 fps clip: Real-ESRGAN x4 on cuda:1, then a lanczos resize
        and a centre crop to 9:16."""
        import urllib.request
        import imageio
        import spandrel
        w = "/kaggle/tmp/realesr-animevideov3.pth"
        os.makedirs("/kaggle/tmp", exist_ok=True)
        if not os.path.exists(w):
            urllib.request.urlretrieve(UPSCALER, w)
        net = spandrel.ModelLoader().load_from_file(w).model.eval().half().to("cuda:1")
        writer = imageio.get_writer(path, fps=16, codec="libx264", quality=9, macro_block_size=8,
                                    pixelformat="yuv420p")
        with torch.no_grad():
            for k in range(0, len(frames), 4):
                x = torch.from_numpy(np.ascontiguousarray(frames[k:k + 4])).permute(0, 3, 1, 2).half().to("cuda:1")
                y = net(x).clamp(0, 1).permute(0, 2, 3, 1).float().cpu().numpy()
                for f in y:
                    im = Image.fromarray((f * 255).round().astype(np.uint8))
                    s = 1920 / im.height
                    im = im.resize((round(im.width * s), 1920), Image.LANCZOS)
                    left = (im.width - 1080) // 2
                    writer.append_data(np.asarray(im.crop((left, 0, left + 1080, 1920))))
        writer.close()
        del net
        torch.cuda.empty_cache()

    for quant, offload in (("Q4_K_M", "model"),):
        if len(state["clips"]) == len(JOBS) or time.time() - T0 > BUDGET:
            break
        tag = f"{quant}/{offload}"
        try:
            pipe = build(quant, offload)
        except Exception:
            state["failed"][f"build {tag}"] = traceback.format_exc()[-900:]
            save()
            gc.collect()
            torch.cuda.empty_cache()
            continue
        state.setdefault("loaded_s", {})[tag] = round(time.time() - T0)
        save()
        for job in JOBS:
            i = job["i"]
            if str(i) in state["clips"]:
                continue
            src = Image.open(io.BytesIO(base64.b64decode(job["img"]))).convert("RGB")
            for hgt, wid, frames in TRIES:
                if time.time() - T0 > BUDGET:
                    state["failed"][str(i)] = "time budget"
                    break
                t = time.time()
                torch.cuda.reset_peak_memory_stats(0)
                key = f"{i}@{wid}x{hgt}x{frames} {tag}"
                try:
                    out = pipe(image=src.resize((wid, hgt), Image.LANCZOS), prompt_embeds=embeds[i], height=hgt,
                               width=wid, num_frames=frames, guidance_scale=1.0, guidance_scale_2=1.0,
                               num_inference_steps=4, generator=torch.Generator("cuda:0").manual_seed(4242 + i),
                               output_type="np").frames[0]
                    if np.isnan(out).any() or float(np.nanmean(out)) < 0.05:
                        raise RuntimeError("blank or broken frames")
                    export_to_video(out, os.path.join(OUT, f"clip_{i:02d}.mp4"), fps=16)
                    tu = time.time()
                    try:
                        upscale(out, os.path.join(OUT, f"up_{i:02d}.mp4"))
                        state.setdefault("upscaled_s", {})[str(i)] = round(time.time() - tu)
                    except Exception:
                        state["failed"][f"upscale {i}"] = traceback.format_exc()[-700:]
                    state["clips"][str(i)] = {"size": f"{wid}x{hgt}", "frames": frames, "how": tag,
                                              "secs": round(time.time() - t),
                                              "peak_gb": round(torch.cuda.max_memory_allocated(0) / 2**30, 1)}
                    save()
                    break
                except torch.cuda.OutOfMemoryError:
                    state["failed"][key] = "out of GPU memory"
                except Exception:
                    state["failed"][key] = traceback.format_exc()[-700:]
                gc.collect()
                torch.cuda.empty_cache()
                save()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
except Exception:
    state["fatal"] = traceback.format_exc()[-1500:]
save()
