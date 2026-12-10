# Speech and performance

- **Ids.** Every voice gets an id, `(S1)`, `(S2)` and so on, in the order the voices are first heard, and keeps it in every shot. Two numbered voices speaking or singing together are `(S1,S2)`. Someone who never makes a vocal sound has no id.
- **The voice.** At first hearing: apparent age, gender, pitch, timbre, pace, accent and attitude, and where it comes from, on screen or off it and in which direction.
- **The form.** The speaker's description, id, action and delivery sit outside the tag. Inside `<d>` go a language tag in square brackets and the spoken words alone: The man (S2), in a dry, tired voice, says: <d>[English] the words</d>. Words in another language keep their own language and tag.
- **Exact words.** Keep the person's lines word for word, with their punctuation. Never translate, tidy or shorten them. When a request asks for speech without giving words, write short, natural lines that fit the time.
- **Endings.** End every complete line with `.`, `?` or `!` before `</d>`. A line cut off by the end of the clip ends with `<cutoff>`. A line that carries across a cut has `<scenetrans>` where it breaks, in both shots.
- **Delivery.** How the line is said, with visible signs, and any sound around it, such as a laugh before it or a breath after.
- **The mouth.** Lips move with the words; when the line ends, the mouth closes. A speaker faces the camera or is in profile, not turned away.
- **The listener.** Say how the listener reacts, in visible parts, or that the listener does not react at all and keeps staring.
- **No extra lines.** After the last line of the clip, state that nobody says anything more. After a line meant to stand alone, state that the others stay silent. H3 adds speech nobody wrote when the clip leaves room for it.
- **Not speech.** Laughs, gasps, breaths, screams, sobs and growls are sounds, written in the beat and in `overall_soundscape`, never inside `<d>`.
- **Voiceover.** Written "says in an off-screen voiceover", with the on-screen character's lips staying closed.
- **Singing.** Written the same way as speech, with the delivery saying it is sung.
- **Full reference.** A Subject who speaks is `<Subject N> (Sx)`. A voice that belongs to no defined Subject is a short voice description with its id.
- **Time.** About three words a second, with room for the breath before and the reaction after.
