"""Native-style Ming-Image support and beyond-upstream speed optimizations for ComfyUI."""

from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .integration import register_model
from .nodes import MingNativeSpeedPatch, MingNativeTextEncodeEdit, MingNativeTextEncoderLoader


class MingNativeExtension(ComfyExtension):
    @override
    async def on_load(self):
        register_model()

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [MingNativeTextEncoderLoader, MingNativeSpeedPatch, MingNativeTextEncodeEdit]


async def comfy_entrypoint() -> MingNativeExtension:
    return MingNativeExtension()
