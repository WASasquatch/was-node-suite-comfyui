"""LiteCa Feature Cache: sampling steps taken from low-rank feature caches of the full steps."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.log import get_logger
from ...modules.model import liteca

logger = get_logger("nodes.sampling.liteca")

NODE_NAME = "LiteCa Feature Cache"

DEFAULT_SPEED = "balanced"
CUSTOM = "custom"


def parse_stream_ranks(text: str) -> dict[str, int]:
    """Stream ranks from a list such as ``video:3, audio:1``.

    Args:
        text: ``name:rank`` pairs separated by commas or spaces.

    Returns:
        The rank of each named stream.

    Raises:
        ValueError: A pair is not a name, a colon and a whole number from 0 to 8.
    """
    ranks = {}
    for part in str(text or "").replace(",", " ").split():
        name, colon, value = part.partition(":")
        if not colon or not name or not value.isdigit() or int(value) > 8:
            raise ValueError(
                f"stream_ranks entry `{part}` is not a stream name, a colon and a rank from 0 to 8, "
                "such as video:3, audio:1."
            )
        ranks[name.strip().lower()] = int(value)
    return ranks


class LiteCaFeatureCache(io.ComfyNode):
    """Sample some steps in full and rebuild the rest from LiteCa's caches."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASLiteCa",
            display_name=NODE_NAME,
            search_aliases=[
                "WASLiteCa",
                NODE_NAME,
                "liteca",
                "feature cache",
                "taylorseer",
                "step cache",
                "sampling speedup",
            ],
            category="WAS Suite/Sampling",
            description=(
                "Make sampling faster by running some steps through the whole transformer and "
                "rebuilding the rest from LiteCa's caches: one residual and a few gate-weighted "
                "feature caches per full step, re-weighted at every full step. Works on MiniMax H3, "
                "Qwen-Image, FLUX.1, FLUX.2, HunyuanVideo and Wan with any sampler. A hybrid mode "
                "forecasts the denoised latent instead."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip=(
                        "The diffusion model to sample, after every LoRA and patch: MiniMax H3, "
                        "Qwen-Image, FLUX.1, FLUX.2, HunyuanVideo or Wan."
                    ),
                ),
                io.Combo.Input(
                    "settings", options=[*liteca.SPEEDS, CUSTOM], default=DEFAULT_SPEED,
                    display_name="speed",
                    tooltip=(
                        "`quality`, `balanced`, `fast` = full steps planned from the run's step "
                        "count: the first 15% and the last full, then up to 1, 2 or 3 cached steps "
                        "in a row from 20 steps, every other step under 20. `custom` = the six "
                        "values below."
                    ),
                ),
                io.Float.Input(
                    "start_percent", default=0.15, min=0.0, max=0.99, step=0.01,
                    tooltip=(
                        "Share of the run that samples in full before any step is cached, under the "
                        "speeds: 0.15 = default; higher keeps more of the composition's steps full."
                    ),
                ),
                io.Float.Input(
                    "end_percent", default=0.9, min=0.01, max=1.0, step=0.01,
                    tooltip=(
                        "Share of the run after which every step samples in full: 0.9 = the last tenth; "
                        "1.0 = only the last step; 0.7 keeps the final 30% full, where speech forms."
                    ),
                ),
                io.Int.Input(
                    "gate_rank", default=3, min=0, max=8,
                    tooltip=(
                        "Feature caches kept beside the residual cache: 3 = MiniMax H3's published "
                        "value, 1 for the other models; 0 = residual caching. Each one more is one "
                        "more hidden-state copy."
                    ),
                ),
                io.Int.Input(
                    "warmup_steps", default=8, min=1, max=200,
                    tooltip=(
                        "Leading steps that all sample in full. Published for 50 steps: 8 = MiniMax "
                        "H3 and Wan, 5 = Qwen-Image and HunyuanVideo, 3 = FLUX. Composition forms "
                        "here, so fewer costs more quality than it saves time."
                    ),
                ),
                io.Int.Input(
                    "refresh_interval", default=5, min=1, max=50,
                    tooltip=(
                        "Steps from one full step to the next after the warm-up: 5 = MiniMax H3, "
                        "HunyuanVideo and Wan published, 6 = Qwen-Image and FLUX; 1 samples every "
                        "step in full. The last step is always full."
                    ),
                ),
                io.Int.Input(
                    "max_order", default=1, min=0, max=4,
                    tooltip=(
                        "Highest derivative the forecast uses: 0 = repeat the last full step, 1 = a "
                        "straight line, MiniMax H3's published value, 2 = a curve, Qwen-Image's and "
                        "FLUX's. One more full step is cached per order."
                    ),
                ),
                io.Combo.Input(
                    "forecast", options=list(liteca.METHODS), default="taylor",
                    tooltip=(
                        "How cached steps are carried forward: `taylor` is "
                        "TaylorSeer, `hermite` is HiCache, `ema` a running average, `reuse` the "
                        "last full step as it is."
                    ),
                ),
                io.Combo.Input(
                    "correction", options=list(liteca.CORRECTIONS), default="ttc",
                    tooltip=(
                        "ttc = re-weight the feature caches at every full step against the "
                        "model's own output layer; fixed = keep every weight at 1."
                    ),
                ),
                io.String.Input(
                    "anchor_steps", default="", optional=True, advanced=True,
                    tooltip=(
                        "Full steps as a list counting from 0, such as 0, 1, 4, 8, 11 for 12 "
                        "steps. Empty follows speed. Replaces the speed's plan or the warm-up "
                        "and interval."
                    ),
                ),
                io.Combo.Input(
                    "schedule", options=list(liteca.SCHEDULES), default="fixed", optional=True,
                    advanced=True,
                    tooltip=(
                        "What picks the full steps. `fixed` = speed; `cg-taylor`, "
                        "`dicache`, `rcs`, `seacache` and, on FLUX.1, `teacache` watch the first "
                        "block each step and refresh when it has drifted by the threshold."
                    ),
                ),
                io.Float.Input(
                    "threshold", default=0.0, min=0.0, max=10.0, step=0.01, optional=True,
                    advanced=True,
                    tooltip=(
                        "Drift a host schedule allows before a full step. 0 = its own: cg-taylor "
                        "0.03, dicache 0.4, rcs 0.1, teacache 0.6, seacache 0.4. Higher means "
                        "fewer full steps."
                    ),
                ),
                io.Combo.Input(
                    "cache_device", options=list(liteca.DEVICES), default="system memory",
                    optional=True, advanced=True,
                    tooltip=(
                        "`system memory` = cached steps wait in RAM and reach the card a chunk at a "
                        "time; `pinned memory` = the same in page-locked RAM, read back faster, within "
                        "ComfyUI's pinned budget; `gpu` = they stay on the card, for cards with room."
                    ),
                ),
                io.Combo.Input(
                    "cache_precision", options=list(liteca.PRECISIONS), default="model",
                    optional=True, advanced=True,
                    tooltip=(
                        "model = caches in the model's own number format; float32 = twice that "
                        "memory; int8 = half of it, read back with one scale per token."
                    ),
                ),
                io.Combo.Input(
                    "rank_policy", options=list(liteca.RANK_POLICIES), default="fixed",
                    optional=True, advanced=True,
                    tooltip=(
                        "`fixed` always uses every feature cache; `auto lowering` drops caches "
                        "that stop helping and never brings one back; `auto free` drops and "
                        "brings back. Both automatic policies need `ttc`."
                    ),
                ),
                io.Float.Input(
                    "rank_tolerance", default=0.02, min=0.0, max=1.0, step=0.01, optional=True,
                    advanced=True,
                    tooltip=(
                        "How much worse than the best choice an automatic rank may be to keep "
                        "fewer caches: 0.02 for 2% of the uncorrected error, 0 always takes the "
                        "best."
                    ),
                ),
                io.Combo.Input(
                    "rank_scope", options=list(liteca.SCOPES), default="global", optional=True,
                    advanced=True,
                    tooltip=(
                        "global = one set of weights for the whole sequence; per_stream = MiniMax "
                        "H3's video, text and sound each weighted and ranked on their own. Under "
                        "quality, balanced and fast it is global."
                    ),
                ),
                io.Combo.Input(
                    "basis_scope", options=list(liteca.BASIS_SCOPES), default="shared",
                    optional=True, advanced=True,
                    tooltip=(
                        "shared = one gate basis from every stream's gates; per_stream = a basis "
                        "per stream. Read with rank_scope per_stream."
                    ),
                ),
                io.String.Input(
                    "stream_ranks", default="", optional=True, advanced=True,
                    tooltip=(
                        "Rank of each MiniMax H3 stream under rank_scope per_stream, such as "
                        "video:3, audio:1. A stream left out uses gate_rank."
                    ),
                ),
                io.Float.Input(
                    "ridge", default=0.1, min=0.0, max=10.0, step=0.01, optional=True, advanced=True,
                    tooltip=(
                        "Ridge weight of the correction fit: 0.1; 0 fits exactly, 1 holds the weights "
                        "nearer 0. hybrid uses at least 0.25."
                    ),
                ),
                io.Float.Input(
                    "bound_low", default=-5.0, min=-100.0, max=0.0, step=0.1, optional=True,
                    advanced=True,
                    tooltip=(
                        "Lowest correction weight: -5; 0 never lets a cache push the other way. hybrid "
                        "goes no lower than -1.5."
                    ),
                ),
                io.Float.Input(
                    "bound_high", default=5.0, min=1.0, max=100.0, step=0.1, optional=True,
                    advanced=True,
                    tooltip=(
                        "Highest correction weight: 5; 1 never strengthens a cache past its own size. "
                        "hybrid goes no higher than 1.5."
                    ),
                ),
                io.Int.Input(
                    "fit_min_gap", default=1, min=1, max=50, optional=True, advanced=True,
                    tooltip=(
                        "Fewest steps since the last full step for a correction fit: 1 fits at "
                        "every full step, 2 skips the warm-up's back to back steps."
                    ),
                ),
                io.Float.Input(
                    "ema_alpha", default=0.5, min=0.01, max=1.0, step=0.01, optional=True,
                    advanced=True,
                    tooltip="Weight of each newer full step in the ema forecast: 0.5; 1 is the last step alone.",
                ),
                io.Combo.Input(
                    "capture_device", options=list(liteca.CAPTURES), default="auto", optional=True,
                    advanced=True,
                    tooltip=(
                        "Where a full step adds up its feature caches: `auto` = on the card when they take "
                        "under 15% of it, else in RAM; `gpu` = on the card, fastest; `system memory` = in RAM. "
                        "Same result each way."
                    ),
                ),
                io.Combo.Input(
                    "mode", options=list(liteca.MODES), default="liteca", optional=True,
                    tooltip=(
                        "`liteca` = the paper's method: each cached step forecast from the residual "
                        "caches. `hybrid` = each cached step starts from the last full step's block "
                        "output, the denoised latent carries the forecast, the correction stays within "
                        "-1.5 to 1.5, and noise-adding samplers keep every step."
                    ),
                ),
                io.Boolean.Input(
                    "colour_carry", default=True, optional=True, advanced=True,
                    tooltip=(
                        "On cached steps, keep the broad colour and tone of the last full step's denoised "
                        "picture and take only fine detail from the cache: `true` = no washed-out colour; "
                        "`false` = the cache rebuilds everything."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(
                    display_name="model",
                    tooltip="The model, sampling with cached steps. Connect it to the sampler.",
                ),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, settings=DEFAULT_SPEED, start_percent=0.15, end_percent=0.9, gate_rank=3, warmup_steps=8, refresh_interval=5,
                max_order=1, forecast="taylor", correction="ttc", anchor_steps="",
                rank_policy="fixed", rank_tolerance=0.02, rank_scope="global", basis_scope="shared",
                stream_ranks="", ridge=0.1, bound_low=-5.0, bound_high=5.0, fit_min_gap=1,
                ema_alpha=0.5, cache_precision="model", cache_device="system memory", schedule="fixed",
                threshold=0.0, capture_device="auto", mode="liteca", colour_carry=True) -> io.NodeOutput:
        """Patch the model to take steps from LiteCa's caches.

        Args:
            model: The model.
            settings: The speed: ``quality``, ``balanced``, ``fast`` or ``custom``.
            start_percent: Share of the run sampled in full first, under the speeds.
            end_percent: Share of the run after which every step is full.
            gate_rank: Feature caches kept beside the residual cache.
            warmup_steps: Leading steps sampled in full.
            refresh_interval: Steps between full steps after the warm-up.
            max_order: Highest derivative of the forecast.
            forecast: The forecaster.
            correction: ``ttc`` or ``fixed``.
            anchor_steps: Full steps as a list, or empty.
            rank_policy: How many feature caches stay in use.
            rank_tolerance: Slack an automatic rank accepts.
            rank_scope: ``global`` or ``per_stream``.
            basis_scope: ``shared`` or ``per_stream``.
            stream_ranks: Rank of each named stream.
            ridge: Ridge weight of the correction fit.
            bound_low: Lowest correction weight.
            bound_high: Highest correction weight.
            fit_min_gap: Fewest steps since the last full step for a fit.
            ema_alpha: Weight of each newer step in the ``ema`` forecast.
            cache_precision: ``model``, ``float32`` or ``int8``.
            cache_device: ``gpu`` or ``system memory``.
            schedule: ``fixed`` or a host schedule.
            threshold: The host schedule's threshold; 0 takes its own.
            capture_device: ``auto``, ``gpu`` or ``system memory``.
            mode: ``liteca`` or ``hybrid``.
            colour_carry: Whether cached steps keep the last full step's broad colour.

        Returns:
            The patched model.
        """
        chosen = liteca.Settings(
            speed=str(settings), start_percent=float(start_percent), end_percent=float(end_percent),
            gate_rank=int(gate_rank), warmup_steps=int(warmup_steps),
            refresh_interval=int(refresh_interval), max_order=int(max_order),
            forecast=str(forecast), correction=str(correction), rank_policy=str(rank_policy),
            rank_tolerance=float(rank_tolerance), rank_scope=str(rank_scope),
            basis_scope=str(basis_scope), stream_ranks=parse_stream_ranks(stream_ranks),
            anchor_steps=str(anchor_steps or ""), ridge=float(ridge), bound_low=float(bound_low),
            bound_high=float(bound_high), fit_min_gap=int(fit_min_gap), ema_alpha=float(ema_alpha),
            cache_precision=str(cache_precision), cache_device=str(cache_device),
            schedule=str(schedule), threshold=float(threshold), capture_device=str(capture_device),
            mode=str(mode or "liteca"), colour_carry=bool(colour_carry),
        )
        patched, binding, used = liteca.apply(model, chosen, node_id=cls.hidden.unique_id)
        plan = ("full steps planned from the step count" if used.speed in liteca.SPEEDS
                else f"warm-up {used.warmup_steps}, every {used.refresh_interval} steps")
        logger.info(
            "%s on %s, %s: %s, %s order %d, rank %d, %s, %s",
            NODE_NAME, binding.name, used.speed, plan, used.forecast, used.max_order, used.gate_rank,
            used.correction, used.mode,
        )
        return io.NodeOutput(patched)
