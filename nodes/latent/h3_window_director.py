"""A MiniMax H3 clip sampled one context window a run, each window kept until the take is finished."""

from __future__ import annotations

import copy

from comfy_api.latest import io

from ...modules import log
from ...modules.interface import run_result
from ...modules.sampling import h3_window_chain, h3_window_takes

logger = log.get_logger("nodes.h3_window_director")

NODE_NAME = "MiniMax H3 Window Director"

#: What a run does, set by the node's buttons: the first is a plain Run.
ACTIONS = ["next", "approve", "reroll", "rewind", "replace", "blend", "join", "reset"]

#: What a window's run hands on.
PREVIEWS = ["this window", "all windows so far"]

#: The key the take's state is handed to the node's panel under.
STATUS_KEY = "was_h3_take"


def _chained(guider) -> bool:
    """Whether a guider's model samples MiniMax H3 windows one after another."""
    import comfy.patcher_extension

    wrappers = getattr(getattr(guider, "model_patcher", None), "wrappers", None) or {}
    return h3_window_chain.KEY in (wrappers.get(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE) or {})


def _cut(samples, span, dims):
    """A video and sound latent cut to ``(start, end)`` of each stream."""
    import comfy.nested_tensor

    parts = list(samples.unbind()) if getattr(samples, "is_nested", False) else [samples]
    cut = [part.narrow(dims[index], start, end - start)
           for index, (part, (start, end)) in enumerate(zip(parts, span))]
    return comfy.nested_tensor.NestedTensor(cut) if len(cut) > 1 else cut[0]


class MiniMaxH3WindowDirector(io.ComfyNode):
    """Sample a MiniMax H3 clip one context window a run."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMiniMaxH3WindowDirector",
            display_name=NODE_NAME,
            search_aliases=[
                "WASMiniMaxH3WindowDirector", NODE_NAME, "minimax h3", "window director", "window by window",
                "approve windows", "re-roll window", "context windows",
            ],
            category="WAS Suite/Latent/Video",
            is_output_node=True,
            description=(
                "Sample a long MiniMax H3 clip one context window a run, in place of a custom sampler. Look at "
                "each window, then approve it, make it again or go back to an earlier one, and blend the windows "
                "once all are made. The model, prompt and settings can change between windows."
            ),
            inputs=[
                io.Noise.Input("noise", tooltip="The starting noise, as a custom sampler takes it."),
                io.Guider.Input(
                    "guider",
                    tooltip="A guider whose model came through MiniMax H3 Context Windows with chain_until below 1.",
                ),
                io.Sampler.Input("sampler", tooltip="The sampler, as a custom sampler takes it."),
                io.Sigmas.Input("sigmas", tooltip="The noise levels, as a custom sampler takes them."),
                io.Latent.Input(
                    "latent_image",
                    tooltip="The H3 video and sound latent wired into MiniMax H3 Context Windows.",
                ),
                io.String.Input(
                    "take", default="take1",
                    tooltip=(
                        "The take's name: its windows and the seed of its first run are kept in "
                        "output/was_window_director/<take>. `take1` = default; a new name starts a new take."
                    ),
                ),
                io.Boolean.Input(
                    "new_seed_on_reroll", default=False,
                    tooltip=(
                        "`false` = default, a window made again keeps its noise, so it changes only with its prompt, "
                        "model or settings; `true` = it draws new noise each time."
                    ),
                ),
                io.Boolean.Input(
                    "keep_later_steps", default=False,
                    tooltip=(
                        "`false` = default; `true` = each window also keeps its state at every step after the "
                        "chained ones, so the take can be blended from a later step without remaking windows. "
                        "Needs finished_handoff; costs disk space."
                    ),
                ),
                io.Combo.Input(
                    "preview", options=PREVIEWS, default=PREVIEWS[0],
                    tooltip=(
                        "What a window's run hands on: `this window` = default, the window alone with the frames "
                        "it shares with the one before; `all windows so far` = the clip up to it. Blend and Join "
                        "hand on the whole clip."
                    ),
                ),
                io.Combo.Input(
                    "action", options=ACTIONS, default=ACTIONS[0], advanced=True,
                    tooltip=(
                        "Set by the panel's buttons: `next` = default, make the window waiting, or remake it; "
                        "`approve` = keep it and make the next; `blend` = finish the take."
                    ),
                ),
                io.Int.Input(
                    "window", default=1, min=1, max=9999, advanced=True,
                    tooltip="The window, from 1, `rewind` and `replace` act on; set by picking a window on the panel.",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="latent", tooltip="The window made, the take so far, or the whole clip."),
                io.String.Output(display_name="report", tooltip="What the run did and how far the take is."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("NaN")

    @classmethod
    def execute(cls, noise, guider, sampler, sigmas, latent_image, take="take1", new_seed_on_reroll=False,
                keep_later_steps=False, preview=PREVIEWS[0], action=ACTIONS[0], window=1) -> io.NodeOutput:
        """Make one window of the take, or finish or clear the take.

        Raises:
            ValueError: The guider's model does not chain MiniMax H3 windows, or the take was
                made with other settings.
        """
        from comfy_execution.graph_utils import ExecutionBlocker
        from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced

        name = h3_window_takes.run_name(take)
        store = h3_window_takes.Take(h3_window_takes.folder_for(name), name)
        subfolder = f"{h3_window_takes.FOLDER}/{name}"
        action = action if action in ACTIONS else ACTIONS[0]
        if action == "reset":
            store.clear()
            status = {"run": name, "subfolder": subfolder, "total": 0, "approved": 0, "pending": 0,
                      "message": "take cleared. Run makes window 1", "previews": {}, "windows": []}
            run_result.publish(status=run_result.OK, summary=f"take '{name}' cleared")
            return io.NodeOutput(ExecutionBlocker(None), status["message"], ui={STATUS_KEY: [status]})
        if not _chained(guider):
            raise ValueError(
                f"{NODE_NAME} needs a guider whose model came through MiniMax H3 Context Windows or MiniMax H3 "
                f"Context Window Prompts with chain_until below 1, the way windows are made one after another.")

        kept = store.meta() or {}
        if (type(noise).__name__ == "Noise_RandomNoise" and isinstance(kept.get("seed"), int)
                and kept["seed"] != getattr(noise, "seed", None)):
            from comfy_extras.nodes_custom_sampler import Noise_RandomNoise

            # A take keeps the seed its first window was made with.
            noise = Noise_RandomNoise(kept["seed"])
        direction = h3_window_takes.Direction(store, action, int(window), bool(new_seed_on_reroll),
                                              bool(keep_later_steps))
        direction.preview = preview if preview in PREVIEWS else PREVIEWS[0]
        directed = copy.copy(guider)
        directed.model_options = {**guider.model_options, h3_window_chain.DIRECTION: direction}
        try:
            made = SamplerCustomAdvanced.execute(noise, directed, sampler, sigmas, latent_image)
        except Exception:
            if direction.status:
                cls._publish(direction, subfolder, failed=True)
            raise
        if not direction.handled:
            raise ValueError(
                f"{NODE_NAME}: the chained sampler did not take this run. Wire the latent_image given to MiniMax H3 "
                f"Context Windows here, and keep chain_until below 1.")
        out = dict(made.args[0])
        if direction.span is not None:
            out["samples"] = _cut(out["samples"], direction.span, direction.dims)
        out.pop("noise_mask", None)
        status = cls._publish(direction, subfolder)
        return io.NodeOutput(out, status.get("message", ""), ui={STATUS_KEY: [status]})

    @classmethod
    def _publish(cls, direction, subfolder: str, failed: bool = False) -> dict:
        """Publish the take's state and hand it back for the panel."""
        status = {**direction.status, "subfolder": subfolder}
        message = status.get("message", "")
        run_result.publish(
            status=run_result.ERROR if failed else run_result.OK,
            summary=f"take '{status.get('run', '')}': {message}",
            counts={"windows": int(status.get("total", 0)), "approved": int(status.get("approved", 0)),
                    "waiting": int(status.get("pending", 0))},
        )
        return status
