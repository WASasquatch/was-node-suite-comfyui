"""Put an H3 dial on a MiniMax H3 model, steady or following beats, a curve and a mask."""

from __future__ import annotations

import hashlib

from comfy_api.latest import io, ui

from ...modules.compat.types import BEAT_KEYS, BEATS, DIAL
from ...modules.sampling import h3_dials


class H3ApplyDial(io.ComfyNode):
    """Steer a MiniMax H3 model with one dial; chain several to stack and layer them."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3ApplyDial",
            display_name="H3 Apply Dial",
            search_aliases=["WASH3ApplyDial", "H3 Apply Dial", "dials", "steering vector", "audio reactive",
                            "beat reactive", "minimax h3", "dial rack"],
            category="WAS Suite/Sampling",
            is_output_node=True,
            description=(
                "Put a dial on a MiniMax H3 model at a strength, steady over the clip or rising and falling with beat "
                "keys or a beat map curve, and only inside a mask such as Beat Masks. Chain several to stack and "
                "layer them."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model, after any LoRA or an earlier H3 Apply Dial."),
                DIAL.Input("dial", tooltip="The dial, from H3 Load Dial or H3 Make Dial."),
                io.Float.Input(
                    "strength", default=1.0, min=-20.0, max=20.0, step=0.05,
                    tooltip="`1.0` = the dial's own size; `-1.0` = toward its first side; past about 1.5 scenes restage and quality drops.",
                ),
                io.Combo.Input(
                    "blend", options=list(h3_dials.BLENDS), default="add",
                    tooltip=(
                        "How it joins the dials before it: `add` = summed with them; `over` = laid over them where its "
                        "drive is up; `hold` = its direction removed from the steady dials, strength ignored."
                    ),
                ),
                io.Int.Input(
                    "steps", default=6, min=0, max=200,
                    tooltip=(
                        "Steps a driven dial is blended on, from the first: `6` = default; `2` = shape only, cleaner "
                        "detail; `0` = every step. Each driven dial costs one more model call on those steps."
                    ),
                ),
                io.Combo.Input(
                    "envelope", options=list(h3_dials.ENVELOPES), default="constant",
                    tooltip=(
                        "Strength over the steps for a dial with no drive: `constant`; `early` = gone by the midpoint; "
                        "`late` = rising from the midpoint; `bell` = peaking midway; `manual` = the drawn envelope_curve."
                    ),
                ),
                io.Combo.Input(
                    "curve", options=list(h3_dials.CURVES), default="loudness",
                    tooltip=(
                        "The beat map curve that drives the dial when beats is wired and keys is not, scaled to 0 to 1: "
                        "`loudness`, `onsets`, a drum or beat pulse, or the `low`, `mid`, `high` bands."
                    ),
                ),
                io.Combo.Input(
                    "audio", options=["protect", "follow"], default="protect",
                    tooltip="`protect` = the soundtrack is left alone; `follow` = it is steered on the same curve too, or "
                            "throughout when only a mask drives the dial.",
                ),
                io.Int.Input(
                    "start_frame", default=0, min=0, max=10000000,
                    tooltip="Frame of the drive and mask the clip's first frame is: `0` = the clip starts where they start.",
                ),
                io.Boolean.Input(
                    "positive_only", default=False,
                    tooltip="`false` = every branch is steered; `true` = only the positive prompt, for guidance above 1.",
                ),
                BEAT_KEYS.Input(
                    "keys", optional=True,
                    tooltip="Beat keys from Beat Keys: the dial rises on each key and falls with its envelope.",
                ),
                BEATS.Input(
                    "beats", optional=True,
                    tooltip="A beat map from Audio Beat Map: the dial follows the chosen curve. Keys win when both are wired.",
                ),
                io.Mask.Input(
                    "mask", optional=True,
                    tooltip="Where the dial acts, one plane per clip frame at 24 fps, such as Beat Masks: white = the dial, black = none.",
                ),
                io.String.Input(
                    "envelope_curve", default="", optional=True,
                    tooltip=(
                        "The `manual` envelope, drawn on the node: across = first step to last, up = 0 to full strength. "
                        "Text form `0,0;128,255;255,0`; empty = flat."
                    ),
                ),
                io.String.Input(
                    "blocks", default="", optional=True,
                    tooltip=(
                        "Strength per transformer block, painted on the node, 0 to 2: `blocks.0-24=1;blocks.25-49=0` "
                        "= the first half only; empty = every block at 1."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model", tooltip="The model with the dial, for the guider or the next H3 Apply Dial."),
                io.String.Output(display_name="report", tooltip="The dial, its drive and how many dials the model carries."),
                io.Image.Output(
                    display_name="plot",
                    tooltip="The strip drawn on the node: the dial's strength per frame of its drive, or over the steps.",
                ),
            ],
        )

    @classmethod
    def execute(cls, model, dial, strength, blend, steps, envelope, curve, audio, start_frame, positive_only,
                keys=None, beats=None, mask=None, envelope_curve="", blocks="") -> io.NodeOutput:
        """Add the dial to the model's chain."""
        from ...modules.lora import curve as lora_curve

        if not h3_dials.is_dial(dial):
            raise ValueError("dial takes a dial from H3 Load Dial, H3 Make Dial or H3 Combine Dials")
        vec = dial["vec"].float().cpu()
        drive = h3_dials.drive_curve(keys, None if keys is not None else beats, curve)
        planes = None if mask is None else mask.reshape(-1, mask.shape[-2], mask.shape[-1]).float().cpu()
        tag = hashlib.sha1(f"{id(keys)}-{id(beats)}-{curve}-{id(mask)}-{blend}-{steps}-{start_frame}-{audio}".encode())
        entry = h3_dials.DialEntry(
            vec=vec, mode=dial.get("mode", "post"), name=str((dial.get("meta") or {}).get("name", "dial")),
            strength=float(strength), blend=blend, envelope=envelope, steps=int(steps), curve=drive, mask=planes,
            start_frame=int(start_frame), audio=audio, positive_only=bool(positive_only), group=tag.hexdigest(),
            envelope_points=lora_curve.points(envelope_curve) if envelope == "manual" else None,
            blocks=h3_dials.block_weights(blocks, h3_dials.block_count(model)) if str(blocks or "").strip() else None,
        )
        patched = h3_dials.apply(model, entry)
        chain = patched.model_options["transformer_options"][h3_dials.CHAIN_KEY]
        report = h3_dials.describe_entry(entry, len(chain))
        picture = h3_dials.plot(entry)
        shown = ui.PreviewImage(picture, cls=cls).as_dict()
        return io.NodeOutput(patched, report, picture, ui={**shown, "text": [report]})
