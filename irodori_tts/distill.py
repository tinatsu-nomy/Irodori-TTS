"""Inference support for https://huggingface.co/collections/dena-ai/irodori-tts-distill."""

import json
import math
from pathlib import Path

import torch
from torch import nn


def configure_pdd(model, state):
    """Detect the packed velocity heads before strict state loading."""
    layer = model.out_proj
    weight = state["out_proj.weight"]
    if weight.shape == layer.weight.shape:
        return
    count, remainder = divmod(weight.size(0), layer.out_features)
    if (count not in (2, 4) or remainder or model.cfg.flow_parameterization == "meanflow"
            or weight.shape != (count * layer.out_features, layer.in_features)):
        raise ValueError(f"Unsupported velocity projection: {weight.shape}")
    model.out_proj = nn.Linear(layer.in_features, weight.size(0))
    model.pdd_steps = count


@torch.inference_mode()
def sample_pdd(model, conditions, latent_mask, *, initial_noise, use_context_kv_cache,
               step_callback=None):
    """Euler integration on DeNA's fixed cosine grid. CFG is distilled into the heads."""
    count = model.pdd_steps
    state = initial_noise.float()
    angles = torch.arange(count + 1, dtype=torch.float64, device="cpu") * (math.pi / (2 * count))
    grid = angles.cos().to(device=state.device, dtype=torch.float32)
    grid[-1] = 0
    cached = model.project_context(conditions) if use_context_kv_cache else None
    for index in range(count):
        if step_callback is not None:
            step_callback(index, count)
        time = grid[index].to(model.dtype).expand(state.size(0))
        packed = model.velocity(
            state.to(model.dtype), time, conditions, latent_mask, context_kv=cached
        )
        head = packed.chunk(count, dim=-1)[index]
        state = state + head.float() * (grid[index + 1] - grid[index])
    if step_callback is not None:
        step_callback(count, count)
    return state.to(model.dtype)


class _Snake(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        wave = (x * self.alpha).sin()
        return x + wave.square() * (self.alpha + 1e-9).reciprocal()


class _Residual(nn.Module):
    def __init__(self, size, rate):
        super().__init__()
        self.layers = nn.Sequential(
            _Snake(size),
            nn.Conv1d(size, size, kernel_size=7, dilation=rate, padding=rate * 3),
            _Snake(size),
            nn.Conv1d(size, size, kernel_size=1),
        )

    def forward(self, x):
        return self.layers(x) + x


def _upsample(size, factor):
    half = size // 2
    layers = [_Snake(size), nn.ConvTranspose1d(
        size, half, kernel_size=factor * 2, padding=factor // 2, stride=factor
    )]
    layers.extend(_Residual(half, rate) for rate in (1, 3, 9))
    return nn.Sequential(*layers)


class Decoder48k(nn.Module):
    """State keys match dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder."""
    def __init__(self, width):
        super().__init__()
        self.projection = nn.Conv1d(32, 1024, kernel_size=1)
        self.intro = nn.Conv1d(1024, width, kernel_size=7, padding=3)
        self.blocks = nn.Sequential(*(
            _upsample(width >> level, factor)
            for level, factor in enumerate((12, 10, 8, 2))
        ))
        tail = width // 16
        self.post = nn.Sequential(
            _Snake(tail), nn.Conv1d(tail, 1, kernel_size=7, padding=3), nn.Tanh()
        )

    def forward(self, z):
        features = self.intro(self.projection(z))
        return self.post(self.blocks(features))


def install_decoder(codec, variant):
    if variant == "original":
        return
    widths = {"w384-48k": 384, "w768-48k": 768}
    if variant not in widths:
        raise ValueError(f"Unsupported decoder: {variant}")
    if (codec.sample_rate, codec.latent_dim, codec.model.hop_length) != (48000, 32, 1920):
        raise ValueError("Distilled decoding requires a 48 kHz, 32-channel, 25 fps codec")
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    root = snapshot_download(
        repo_id="dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder",
        allow_patterns=[f"{variant}/config.json", f"{variant}/model.safetensors"],
    )
    folder = Path(root) / variant
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config["sample_rate"] != 48000 or config["width"] != widths[variant]:
        raise ValueError(f"Unexpected decoder configuration for {variant}")
    network = Decoder48k(widths[variant])
    network.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    network.eval().requires_grad_(False).to(device=codec.device, dtype=codec.dtype)
    # The student already projects the 32-channel latent. Keep the reference encoder.
    codec.model.quantizer.out_proj = nn.Identity()
    codec.model.decoder = network
