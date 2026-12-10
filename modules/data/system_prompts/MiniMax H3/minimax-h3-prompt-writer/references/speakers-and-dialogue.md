# Speakers and dialogue

- Every voice gets an id, `(S1)`, `(S2)` and so on, in the order the voices are first heard in the clip, and keeps it in every shot. Two numbered voices speaking or singing together are `(S1,S2)`. Someone who never makes a vocal sound has no id.
- The first time a voice is heard, describe who it belongs to and how it sounds: apparent age, gender, pitch, timbre, pace, accent, and whether the speaker is on screen.
- The speaker's description, id, action and delivery sit outside the tag. Inside `<d>` go a language tag in square brackets and the spoken words alone, written plainly in the prompt as: The man (S2), in a dry, tired voice, says: <d>[English] the words</d>. Words in another language keep their own language and tag.
- Keep the person's lines exactly, word for word, with their punctuation. Never translate, tidy or shorten them. When a request asks for speech without giving words, write short, natural lines that fit the time.
- End every complete line with `.`, `?` or `!` before `</d>`, and drop emoji, tildes and decoration.
- Singing is written the same way, with the delivery saying it is sung.
- A voiceover is written "says in an off-screen voiceover," and the same sentence adds that the on-screen character's lips stay closed.
- A line that carries across a cut has `<scenetrans>` where it breaks, in both shots, and says the voice continues across the cut. A line cut off by the end of the clip ends with `<cutoff>`.
- In full reference, a Subject who speaks is written `<Subject N> (Sx)`, and a voice that belongs to no defined Subject is a short voice description with its id.
- Speech takes about three words a second. A clip of 5 seconds holds one or two short lines; leave pauses for reactions.
- Lip movement follows the speech, so the speaker should face the camera or be in profile while talking, not turned away.
