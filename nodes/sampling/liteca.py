"""LiteCa Feature Cache: sampling steps taken from low-rank feature caches of the full steps."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.log import get_logger
from ...modules.model import liteca

logger = get_logger("nodes.sampling.liteca")

NODE_NAME = "LiteCa Feature Cache"

PRESET = "model preset"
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
                "Qwen-Image, FLUX.1, FLUX.2, HunyuanVideo and Wan with any sampler."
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
                    "settings", options=[PRESET, CUSTOM], default=PRESET,
                    tooltip=(
                        "model preset = the published warm-up, interval, order and rank: MiniMax "
                        "H3 8, 5, 1, 3; Qwen-Image 5, 6, 2, 1; FLUX 3, 6, 2, 1; HunyuanVideo 5, 5, "
                        "1, 1; Wan 8, 5, 1, 1. custom = the six values below."
                    ),
                ),
                io.Int.Input(
                    "gate_rank", default=1, min=0, max=8,
                    tooltip=(
                        "Feature caches kept beside the residual cache, under custom. 0 = residual "
                        "caching; 1 to 3 follow the model's changing gates more closely for one "
                        "more hidden-state copy each."
                    ),
                ),
                io.Int.Input(
                    "warmup_steps", default=3, min=1, max=200,
                    tooltip=(
                        "Leading steps that all sample in full, under custom: 3 for a 20 step run, "
                        "5 to 8 for 50. Composition forms here, so fewer costs more quality than "
                        "it saves time."
                    ),
                ),
                io.Int.Input(
                    "refresh_interval", default=6, min=1, max=50,
                    tooltip=(
                        "Steps from one full step to the next after the warm-up, under custom: 5 "
                        "samples every 5th step, 1 samples every step in full."
                    ),
                ),
                io.Int.Input(
                    "max_order", default=2, min=0, max=4,
                    tooltip=(
                        "Highest derivative the forecast uses, under custom: 0 = repeat the last "
                        "full step, 1 = a straight line, 2 = a curve. One more full step is cached "
                        "per order."
                    ),
                ),
                io.Combo.Input(
                    "forecast", options=list(liteca.METHODS), default="taylor",
                    tooltip=(
                        "How cached steps are carried forward, under custom: `taylor` is "
                        "TaylorSeer, `hermite` is HiCache, `ema` a running average, `reuse` the "
                        "last full step as it is."
                    ),
                ),
                io.Combo.Input(
                    "correction", options=list(liteca.CORRECTIONS), default="ttc",
                    tooltip=(
                        "ttc = re-weight the feature caches at every full step against the "
                        "model's own output layer; fixed = keep every weight at 1. Read under "
                        "custom."
                    ),
                ),
                io.String.Input(
                    "anchor_steps", default="", optional=True, advanced=True,
                    tooltip=(
                        "Full steps as a list counting from 0, such as 0, 1, 4, 8, 11 for 12 "
                        "steps. Empty uses the warm-up and the interval. Replaces both under "
                        "either setting."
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
                        "model preset it is global."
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
                    tooltip="Ridge weight of the correction fit: 0.1; 0 fits exactly, 1 holds the weights nearer 0.",
                ),
                io.Float.Input(
                    "bound_low", default=-5.0, min=-100.0, max=0.0, step=0.1, optional=True,
                    advanced=True,
                    tooltip="Lowest correction weight: -5; 0 never lets a cache push the other way.",
                ),
                io.Float.Input(
                    "bound_high", default=5.0, min=1.0, max=100.0, step=0.1, optional=True,
                    advanced=True,
                    tooltip="Highest correction weight: 5; 1 never strengthens a cache past its own size.",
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
                    "cache_precision", options=list(liteca.PRECISIONS), default="model",
                    optional=True, advanced=True,
                    tooltip=(
                        "model = caches in the model's own number format, half the memory; "
                        "float32 = caches in full precision, twice the memory."
                    ),
                ),
                io.Combo.Input(
                    "cache_device", options=list(liteca.DEVICES), default="gpu", optional=True,
                    advanced=True,
                    tooltip=(
                        "`gpu` keeps the cached steps on the graphics card; `system memory` keeps "
                        "them in RAM, leaving the card to the model on long or large video. A card "
                        "with no room moves them to RAM by itself, with the same result."
                    ),
                ),
                io.Combo.Input(
                    "schedule", options=list(liteca.SCHEDULES), default="fixed", optional=True,
                    advanced=True,
                    tooltip=(
                        "What picks the full steps. `fixed` = the warm-up and interval; `cg-taylor`, "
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
    def execute(cls, model, settings=PRESET, gate_rank=1, warmup_steps=3, refresh_interval=6,
                max_order=2, forecast="taylor", correction="ttc", anchor_steps="",
                rank_policy="fixed", rank_tolerance=0.02, rank_scope="global", basis_scope="shared",
                stream_ranks="", ridge=0.1, bound_low=-5.0, bound_high=5.0, fit_min_gap=1,
                ema_alpha=0.5, cache_precision="model", cache_device="gpu", schedule="fixed",
                threshold=0.0) -> io.NodeOutput:
        """Patch the model to take steps from LiteCa's caches.

        Args:
            model: The model.
            settings: ``model preset`` or ``custom``.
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
            cache_precision: ``model`` or ``float32``.
            cache_device: ``gpu`` or ``system memory``.
            schedule: ``fixed`` or a host schedule.
            threshold: The host schedule's threshold; 0 takes its own.

        Returns:
            The patched model.
        """
        chosen = liteca.Settings(
            gate_rank=int(gate_rank), warmup_steps=int(warmup_steps),
            refresh_interval=int(refresh_interval), max_order=int(max_order),
            forecast=str(forecast), correction=str(correction), rank_policy=str(rank_policy),
            rank_tolerance=float(rank_tolerance), rank_scope=str(rank_scope),
            basis_scope=str(basis_scope), stream_ranks=parse_stream_ranks(stream_ranks),
            anchor_steps=str(anchor_steps or ""), ridge=float(ridge), bound_low=float(bound_low),
            bound_high=float(bound_high), fit_min_gap=int(fit_min_gap), ema_alpha=float(ema_alpha),
            cache_precision=str(cache_precision), cache_device=str(cache_device),
            schedule=str(schedule), threshold=float(threshold),
        )
        patched, binding, used = liteca.apply(
            model, chosen, node_id=cls.hidden.unique_id, preset=str(settings) == PRESET)
        logger.info(
            "%s on %s: warm-up %d, every %d steps, %s order %d, rank %d, %s",
            NODE_NAME, binding.name, used.warmup_steps, used.refresh_interval, used.forecast,
            used.max_order, used.gate_rank, used.correction,
        )
        return io.NodeOutput(patched)
