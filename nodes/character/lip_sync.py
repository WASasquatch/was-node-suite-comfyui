"""A figure that speaks: its mouth moved by the sounds in a recording."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D


def _models() -> list[str]:
    from ...modules.model import speech_sounds

    return speech_sounds.offered()


class CharacterLipSync(io.ComfyNode):
    """Move a figure's mouth to speech."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASCharacterLipSync",
            display_name="Character Lip Sync",
            search_aliases=["WASCharacterLipSync", "Character Lip Sync", "lipsync", "talk", "speech", "viseme", "phoneme", "mouth", "dialogue",
                            "avatar speaks", "talking head", "blink"],
            category="WAS Suite/3D/Character",
            description=(
                "Make a figure speak a recording in any language. Lips, teeth and tongue take the shape of each sound and run from one into the next as "
                "measured on people, closing on every m, b and p. It blinks, nods on what is stressed and goes along with the figure's own motion."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="The figure, with mouth shapes: from Character Mannequin, or a VRM, Ready Player Me, VRChat or ARKit avatar."),
                io.Audio.Input("audio", tooltip="Speech without music under it: a recording from Load Audio, or a voice from a speech model."),
                io.Combo.Input("speech_model", options=_models(), tooltip="What hears the sounds, from ComfyUI/models/audio_encoders. The 1.3 GB file is fetched on first use where `features.network` is on, and docs/3D.md says where to get it."),
                io.Float.Input("strength", default=1.0, min=0.0, max=3.0, step=0.05, tooltip="How far the mouth opens: `0.6` = mumbled; `1` = as people talk; `1.4` = on a stage, or a figure seen small."),
                io.Float.Input("smooth", default=1.0, min=0.2, max=4.0, step=0.05, tooltip="How far one shape runs into the next: `0.5` = crisp, for slow and clear speech; `1` = talk; `2` = drawled."),
                io.Float.Input("head", default=1.0, min=0.0, max=5.0, step=0.1, tooltip="How much the head moves as it speaks, dipping on the words said loudest: `0` = held still; `1` = as people do; `2` = lively."),
                io.Boolean.Input("blink", default=True, tooltip="`true` = the eyes blink every few seconds; `false` = they stay as the figure's own motion has them."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=io.ControlAfterGenerate.fixed, tooltip="When the blinks come and how the head sways: `0`, `1` and so on."),
                io.Float.Input("lead", default=0.0, min=-1.0, max=1.0, step=0.01, round=0.001, advanced=True, tooltip="Seconds to move the lips against the sound: `0` = as people have them, a little ahead; `0.04` = one film frame earlier; `-0.1` = late."),
                io.Float.Input("fps", default=30.0, min=1.0, max=240.0, step=1.0, advanced=True, tooltip="Shapes a second written to the figure: `30`; `60` for quick talk."),
                io.String.Input("clip", default="", advanced=True, tooltip="Which of its own motions it speaks along with, by name or number, such as `walk` or `0`. Empty = the first."),
                io.String.Input("sounds", optional=True, force_input=True, tooltip="Sounds used in place of listening, one a line as `0.46 w`: the second and the sound. Wire this node's `sounds` through a text node to put one right."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The figure speaking, for Three Load Model and Three Play Animation, and 3D Model Save as glb or usdz."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.Image.Output("picture", tooltip="The recording, its sounds, and over time how far the mouth is open, how round it is, when the lips are shut and the blinks."),
                io.String.Output("sounds", tooltip="Every sound heard, one a line: the second and the sound in the International Phonetic Alphabet."),
                io.Float.Output("seconds", tooltip="How long the recording is, for the frame count of a render."),
                io.String.Output("report", tooltip="How many sounds were heard, which kind of face the figure has and the motion it goes with."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model_3d, audio, speech_model="", strength=1.0, smooth=1.0, head=1.0, blink=True, seed=0, lead=0.05, fps=30.0, clip="",
                sounds=None) -> io.NodeOutput:
        """Hear the sounds and play their shapes on the figure's face.

        Raises:
            ValueError: The figure has no mouth shapes, nothing is said, or ``sounds`` could not be read.
            ModelUnavailable: The speech model is not there.
        """
        import time

        from ...modules.character import motion, speech
        from ...modules.interface import preview
        from ...modules.model import speech_sounds
        from ...modules.model3d import inputs, made, report
        from ...modules.model3d.scene import Animation

        began = time.perf_counter()
        model = inputs.to_model(model_3d)
        kind, face = speech.mouth(model)
        if not kind:
            raise ValueError("this figure has no mouth shapes to speak with. Use Character Mannequin with `face` on, or an avatar with VRM "
                             "expressions, visemes or ARKit blend shapes")
        wave, rate = audio["waveform"][0], int(audio["sample_rate"])
        seconds = wave.shape[-1] / rate
        if sounds is not None and str(sounds).strip():
            heard = speech.read(sounds)
        else:
            heard = speech_sounds.heard(wave, rate, speech_model, made.working_run().halt)
        if not heard:
            raise ValueError("no speech was heard in this recording. Check that it plays and holds a voice, not music alone")
        loud = speech.loudness(wave, rate, seconds, float(fps))
        curves = speech.shapes(heard, seconds, float(fps), loud, float(strength), float(smooth), float(lead))
        eyes = speech.blinking(seconds, float(fps), seed) if blink and "blink" in face else None
        going = motion.clip(model, clip) if any(each.channels for each in model.animations) else None
        if going is None and str(clip).strip():
            raise ValueError(f"the figure has no motion `{str(clip)[:60]}`. Leave `clip` empty, or give it one with Character Motion")
        called = going.name if going is not None else "speech"
        moving = {name: curves[:, index] for index, name in enumerate(speech.MOUTH) if name in face}
        if eyes is not None:
            moving["blink"] = eyes
        before = report.figures(model)
        parts = speech.worn(model, face, moving, float(fps), called)
        sways = False
        if head > 0:
            motion_ = going if going is not None else Animation(name=called)
            sways = speech.headed(model, motion_, speech.nodding(seconds, float(fps), loud, seed) * float(head), float(fps))
            if sways and going is None:
                model.animations.insert(0, motion_)
        if going is not None:
            model.animations.sort(key=lambda each: each is not going)
        lines = [{"visemes": "a face with a shape for every sound", "ARKit": "an ARKit face", "vowels": "a face with vowels alone, its consonants made of them"}[kind] + (", blinks" if eyes is not None else "") + (", the head moves" if sways else ""),
                 f"along with `{called}`" if going is not None else "a motion of its own, `speech`"]
        said = f"{len(heard)} sounds in {seconds:.2f} s"
        answer = made.answer(cls, model, "Character Lip Sync", said, time.perf_counter() - began, lines, before=before,
                             counts={"sounds": len(heard), "parts moved": parts}, facts={"clip": called})
        model_, mesh, text = answer.result
        shown = speech.picture(wave, rate, heard, curves, eyes, float(fps))
        preview.publish_output(shown)
        return io.NodeOutput(model_, mesh, shown, speech.written(heard), seconds, text)
