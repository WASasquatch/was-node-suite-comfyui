# Full reference: video and audio labels

For requests that supply video clips or sound alongside pictures.

- `<Video N>` is kept for whole-video roles: the clip being edited, the clip being continued, or a clip whose camera movement, cutting or rhythm is followed. A person, object or motion taken from a video is still a `<Subject N>` that cites the video.
- `<Audio N>` is a sound file, or the sound of a reference video when that sound is used. It may be copied whole or in part, or followed for a voice's timbre and delivery, a music style, a rhythm or a texture.
- Videos and audio are numbered separately. The same source file can be `<Video 1>` and `<Audio 2>`. A reference video's own sound makes no `<Audio N>` unless that sound is used.
- An `<Audio N>` that gives a speaker's voice names the speaker with their id: `<Audio 1> is the voice-timbre reference for <Subject 1> (S1).` The id comes from the order voices are heard in the target video and is never renumbered here.
- One audio file with several roles is described in one sentence.
- When only a voice's timbre or delivery is referenced, the reference's words do not appear in the new clip.
- Words that exist only inside reused music, with nobody on screen saying them, are cited from the audio without a speaker id.
- Speech that cannot be made out is written `[unclear]`, never guessed.
- In the shots, cite the audio label where its effect begins. In `overall_soundscape` and `non_diegetic_music`, say which layer is copied or referenced, in the field that matches it: ambience in the first, score in the second.
