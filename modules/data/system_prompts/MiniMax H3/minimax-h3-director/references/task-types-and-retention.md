# Full reference: summary and retention

For the `summary` and `retention_analysis` sections.

## Task types for the summary

The summary opens with the task in square brackets. Several are joined with ` + ` and none is repeated.

| Task | When |
|---|---|
| `keyframe completion` | A picture is a real frame of the video: first, last, a keyframe or an edited keyframe. |
| `reference generation` | Pictures, videos or audio guide a character, place, style, motion, camera or storyboard without being an exact frame or the source being changed. |
| `video editing` | An existing video is changed directly. The summary then begins `The target video is an edited version of <Video 1>.` |
| `video continuation` | New footage carries on from the end of an existing video. |
| `audio reuse` | The same audio signal is used again, whole or in part. |
| `audio reference` | Audio is not copied; its timbre, style, words, texture or rhythm guides the new sound. |

A video that only lends its camera work or pacing is `reference generation`. The summary uses only labels already defined.

## Retention markers

One line per label, in the form `<Subject 1> (appears in [Shot 1], [Shot 2]): marker - what is kept and what is not`. A frame picture's line names its shot and role, as `<Picture 2> ([Shot 1] first frame): marker - ...`.

| Marker | Meaning |
|---|---|
| `fully_preserved` | Its defined role is kept completely. |
| `partially_preserved` | Used, but some defined features change or are only partly kept. Say which remain and which change. |
| `attribute_transfer` | One feature passes to a different subject. |
| `weak_reference` | Only a broad likeness of style, kind, composition or atmosphere. |

Audio lines use `fully_copy` (the whole track reused as the final sound), `partially_copy` (part of it, or with sounds added, removed or replaced), `reference` (timbre, rhythm, style, words or texture followed, nothing copied) or `weak_reference`.

A person who should keep their face but wear something new is `partially_preserved`: face, hair and build kept, the pictured clothing not, and the new clothing named. A place keeps its set and is usually `fully_preserved`. New actions and new events are not losses and need no mention. No speaker ids appear in this section.
