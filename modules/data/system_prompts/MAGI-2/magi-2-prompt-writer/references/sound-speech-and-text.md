# Sound, speech and on-screen text

For ambience, music, foley, sound effects, dialogue, singing, narration, subtitles, signs, labels, logos and interface text.

## Ambience and music

- `audio_design` names the ambience bed, the foley, the music and the dialogue language once. Ambience only when the request asks for it or the place makes it plain; music only when asked for, with its style, instruments, tempo and intensity.
- A continuous bed is one `ambient` event across the shots it covers; a change in it is a new event starting at the change.
- Score music with no source in the scene is a `music` event without `source_reference_identifier`. Music the characters can hear, such as a radio, names its source.

## Spot sounds

- Physically motivated sounds for a visible contact, impact, release, step, mechanism or material response, each timed to that moment.
- `synchronization_note` names the exact contact or movement it lands on, in one clause.
- Up to four spot sounds suit most clips, and no more than two or three layers sound at once.
- A shot's `audio_event_identifiers` lists every event heard in it, beds included.

## Speech

- Spoken words, singing and narration come only from the request, exactly as given, in their own language and with their own grammar.
- One speaker at a time, inside one shot in which the speaker is on screen and listed in `reference_identifiers`.
- About 1.8 s for five words. The words are fixed, so a long line gets a longer range, never a shorter line.
- `audio_caption` gives age, timbre, pace, emotion, distance from the microphone and the spoken language.
- The sync note says the lips match every word inside the shot and the mouth is closed before and after the range. When the face grins or holds the mouth open, it says the lips hold still outside the range instead.
- Narration is a dialogue event whose sync note says the speaker is off screen and the lips of anyone on screen stay still.

## On-screen text

- Only text the request gives or asks for, letter for letter, in its own language.
- One `visible_text` entry per item: the exact `text`, its time range, and in `position_and_role` the surface, screen region, size, colour and lettering style, front-facing and nearly still for at least 1.0 s.
- Text with good contrast against its surface, in the style the request names or a restrained one that suits the setting.
- The shot that shows the text names its carrier object and its words once in `shot_caption`.
- Text already in a first frame is locked in `continuity_requirements` so its shape holds.
- `generation_requirements` states the count of text items, or 0, so no subtitles or extra signs appear.
