# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "streamlit>=1.40,<2", "torch>=2.4,<3", "diffusers==0.35.2",
#   "transformers>=4.49,<5", "accelerate>=1.2,<2", "sentencepiece",
#   "ftfy", "imageio[ffmpeg]", "protobuf",
# ]
# ///
"""Start with: uv run reel_studio.py (CUDA GPU and internet for model download)."""
import os
import sys
import tempfile
from pathlib import Path
from threading import Lock


def load_generator():
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

    model = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipe = WanPipeline.from_pretrained(model, vae=vae, torch_dtype=dtype)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    return pipe, Lock()


def studio():
    import streamlit as st
    import torch
    from diffusers.utils import export_to_video

    st.set_page_config(page_title="OpenReel AI")
    st.title("OpenReel AI")
    st.caption("Generate a silent 5-second vertical clip with Wan 2.1 on your GPU.")
    prompt = st.text_area("Describe your shot", placeholder="A paper boat drifting through a rain puddle, low-angle tracking shot")
    if not torch.cuda.is_available():
        st.info("Start this app on a computer with a CUDA-enabled NVIDIA GPU to generate footage.")
    if st.button("Generate video", disabled=not prompt.strip() or not torch.cuda.is_available()):
        try:
            with st.spinner("Preparing the model and rendering your clip…"):
                pipe, lock = st.cache_resource(load_generator)()
                with lock, torch.inference_mode():
                    frames = pipe(prompt=prompt.strip(), height=832, width=480,
                                  num_frames=81, num_inference_steps=40, guidance_scale=5.0).frames[0]
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "openreel.mp4"
                    export_to_video(frames, str(path), fps=16)
                    st.session_state.clip = path.read_bytes()
        except (RuntimeError, OSError, ValueError) as exc:
            st.error(f"Generation failed: {exc}")
    if "clip" in st.session_state:
        st.video(st.session_state.clip)
        st.download_button("Download MP4", st.session_state.clip, "openreel.mp4", "video/mp4")


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is None:
        os.execv(sys.executable, [sys.executable, "-m", "streamlit", "run", __file__, *sys.argv[1:]])
    studio()
