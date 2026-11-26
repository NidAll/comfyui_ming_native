"""Register Ming-Image as a ComfyUI model without modifying ComfyUI files."""

import math

import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.supported_models
import comfy.supported_models_base

from .ming_model import MingNextDiT
from .ming_text import MingImageTokenizer, te


class MingLatent(comfy.latent_formats.LatentFormat):
    latent_channels = 16
    latent_dimensions = 3
    temporal_downscale_ratio = 4
    scale_factor = 8.0064
    latent_rgb_factors = [
        [0.0028, 0.4359, 1.6986], [-0.3094, -0.3620, -0.0783],
        [0.9806, 0.5697, 0.1953], [1.0482, 1.0832, 0.4385],
        [0.0648, -0.0981, -0.2756], [0.8954, -0.0321, -0.2461],
        [-0.8438, -1.0825, -0.4071], [-0.4610, 0.2319, 0.1578],
        [-1.0171, -0.9257, -1.3410], [-0.6377, 0.1949, 0.2250],
        [0.0362, 0.6733, -0.0450], [-0.0530, 0.3718, 0.7762],
        [-0.9903, 0.2123, 0.4190], [-0.2607, -0.7047, -0.1375],
        [0.8319, 0.1645, 0.6854], [0.7366, 0.4105, 0.6899],
    ]
    latent_rgb_factors_bias = [-0.1048, -0.1049, -0.1874]


class MingBaseModel(comfy.model_base.Lumina2):
    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW, device=None):
        comfy.model_base.BaseModel.__init__(self, model_config, model_type, device=device, unet_model=MingNextDiT)
        self.memory_usage_factor_conds = ("ref_frames",)

    def extra_conds(self, **kwargs):
        reference_latents = kwargs.pop("reference_latents", None)
        out = super().extra_conds(**kwargs)
        direct_context = kwargs.get("direct_context")
        if direct_context is not None:
            out["direct_context"] = comfy.conds.CONDRegular(direct_context)
        if reference_latents is not None:
            frames = [self.process_latent_in(lat)[:, :, frame] for lat in reference_latents for frame in range(lat.shape[2])]
            out["ref_frames"] = comfy.conds.CONDList(frames)
        return out

    def extra_conds_shapes(self, **kwargs):
        references = kwargs.get("reference_latents")
        if references is None:
            return {}
        area = sum(lat.shape[2] * math.prod(lat.shape[3:]) for lat in references)
        return {"ref_frames": [1, 16, area]}


class MingModelConfig(comfy.supported_models.ZImage):
    unet_config = {"image_model": "lumina2", "dim": 3840}
    sampling_settings = {"multiplier": 1.0, "shift": 3.16}
    latent_format = MingLatent

    @classmethod
    def matches(cls, unet_config, state_dict=None, unet_key_prefix=""):
        if not super().matches(unet_config, state_dict, unet_key_prefix):
            return False
        if unet_config.get("n_layers") != 30 or unet_config.get("cap_feat_dim") != 2560:
            return False
        if state_dict is None:
            return False
        prefix = unet_key_prefix
        if f"{prefix}__ming_image__" in state_dict:
            return True
        return (
            f"{prefix}cap_pad_token" not in state_dict
            and f"{prefix}dec_net.cond_embed.weight" not in state_dict
        )

    def __init__(self, unet_config):
        config = unet_config.copy()
        config["masked_pad_multiple"] = 32
        super().__init__(config)

    def get_model(self, state_dict, prefix="", device=None):
        return MingBaseModel(self, device=device)

    def clip_target(self, state_dict={}):
        return comfy.supported_models_base.ClipTarget(MingImageTokenizer, te())


def register_model():
    if hasattr(comfy.supported_models, "MingImage"):
        return
    models = comfy.supported_models.models
    if MingModelConfig not in models:
        models.insert(models.index(comfy.supported_models.ZImage), MingModelConfig)
