"""Memory held outside torch, such as a llama.cpp model, entered in ComfyUI's model management.

ComfyUI makes room for a :class:`HeldModel` before it loads and frees it through its release
callback whenever it unloads models.
"""

from __future__ import annotations

import gc
import threading

from .. import log

__all__ = ["HeldModel", "gpu_allowed", "hold"]

logger = log.get_logger(__name__)


class HeldModel:
    """One model held outside torch and the ComfyUI entry that can unload it.

    Attributes:
        name: What ComfyUI's model management calls the model in its log.
        size: Bytes the model holds on :attr:`device`.
        device: The device the model takes memory on.
        alive: True from :meth:`loaded` until the model is released.
    """

    def __init__(self, name: str, release, device=None):
        self.name = str(name)
        self.size = 0
        self.alive = False
        self._release = release
        self._lock = threading.RLock()
        self._before = None
        self.device = device
        self.patcher = None

    def claim(self, size: int) -> None:
        """Make room for a model about to load, as ComfyUI does for its own.

        Args:
            size: Bytes the model is expected to take on the device.
        """
        management = _management()
        self.size = max(1, int(size))
        if management is None:
            return
        if self.device is None:
            self.device = management.get_torch_device()
        if self.device.type == "cpu":
            return
        if self.patcher is None:
            self.patcher = _patcher(self, management)
        if self.patcher is None:
            return
        management.load_models_gpu([self.patcher])
        self._before = _free(management, self.device)

    def loaded(self, minimum: int = 0) -> None:
        """Mark the model resident, sized by the memory its load took when that can be read.

        Args:
            minimum: Bytes the entry reports at least, for a model that takes more after loading.
        """
        management = _management()
        if management is not None and self._before is not None:
            taken = self._before - _free(management, self.device)
            if taken > 0:
                self.size = int(taken)
        self.size = max(int(self.size), int(minimum))
        self._before = None
        self.alive = True
        logger.debug("%s holds %.2f GB on %s", self.name, self.size / 2**30, self.device)

    def room(self, memory: int) -> None:
        """Free other models on the device until ``memory`` bytes are free, keeping this one.

        Args:
            memory: Bytes of working memory wanted, or ``1e30`` to free every other model.
        """
        management = _management()
        if management is None or self.device is None or self.device.type == "cpu":
            return
        keep = [entry for entry in management.current_loaded_models if entry.model is self.patcher]
        needed = min(float(memory), 1e30) + management.extra_reserved_memory()
        management.free_memory(needed, self.device, keep_loaded=keep)

    def forget(self) -> None:
        """Take the entry out of ComfyUI's list after the model was freed by its owner.

        Does nothing once ComfyUI has unloaded it.
        """
        with self._lock:
            if not self.alive and self._before is None:
                return
            self.alive = False
            self._before = None
        management = _management()
        patcher = self.patcher
        if management is None or patcher is None:
            return
        unload = getattr(management, "unload_model_and_clones", None)
        if unload is not None:
            unload(patcher)

    def evicted(self) -> int:
        """Free the model on ComfyUI's request for its memory.

        Returns:
            Bytes freed.
        """
        with self._lock:
            if not self.alive:
                return 0
            self.alive = False
        freed = self.size
        try:
            self._release()
        except Exception as error:
            logger.warning("%s did not release cleanly when ComfyUI unloaded it: %s", self.name, error)
        gc.collect()
        logger.info("ComfyUI unloaded %s, freeing %.2f GB", self.name, freed / 2**30)
        return freed


def hold(name: str, release, device=None) -> HeldModel:
    """A :class:`HeldModel` for a model about to load.

    Args:
        name: What ComfyUI's model management calls the model in its log.
        release: Zero-argument callable that frees the model and drops every reference the
            pack keeps to it.
        device: The ``torch.device`` it loads onto, or ``None`` for ComfyUI's compute device.

    Returns:
        The handle, not yet entered: call :meth:`HeldModel.claim` before loading and
        :meth:`HeldModel.loaded` after.
    """
    return HeldModel(name, release, device)


def gpu_allowed() -> bool:
    """False when ComfyUI computes on the CPU, as with ``--cpu``."""
    management = _management()
    if management is None:
        return True
    return management.get_torch_device().type != "cpu"


def _management():
    """``comfy.model_management``, or ``None`` outside a ComfyUI process."""
    try:
        import comfy.model_management as model_management
    except ImportError:
        return None
    return model_management


def _free(management, device) -> int:
    """Bytes free on a device, read the way ComfyUI reads them."""
    try:
        return int(management.get_free_memory(device))
    except Exception as error:
        logger.debug("free memory on %s is unknown (%s)", device, error)
        return 0


def _patcher(held: HeldModel, management):
    """A ``ModelPatcher`` whose loads and unloads act on ``held``, or ``None`` without one."""
    try:
        import torch
        import comfy.model_patcher
    except ImportError as error:
        logger.debug("comfy.model_patcher will not import (%s), so %s is not tracked", error, held.name)
        return None

    class HeldPatcher(comfy.model_patcher.ModelPatcher):
        """Reports ``held``'s memory and releases it when ComfyUI unloads it."""

        def model_size(self):
            return max(1, held.size)

        def loaded_size(self):
            return held.size if held.alive else 0

        def current_loaded_device(self):
            return self.load_device if held.alive else self.offload_device

        def lowvram_patch_counter(self):
            return 0

        def model_patches_to(self, device):
            return None

        def model_dtype(self):
            return torch.float16

        def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
            return 0

        def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
            return 0

        def detach(self, unpatch_all=True):
            held.evicted()
            return self.model

    title = "".join(character for character in held.name if character.isalnum()) or "HeldModel"
    stand = type(title, (torch.nn.Module,), {"__module__": __name__})()
    stand.device = None
    return HeldPatcher(
        stand, load_device=held.device, offload_device=management.unet_offload_device(),
        size=max(1, held.size),
    )
