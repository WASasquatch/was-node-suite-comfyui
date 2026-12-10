# Full reference: subjects and pictures

For `subject_definitions`, when pictures define who and what appears rather than giving exact frames.

- A `<Subject N>` is the thing the video uses, not the file: a person, a creature, an object, a place, a costume, a prop, an interface, an effect, a style, a pose or an expression. One picture can give several Subjects, and one Subject can draw on several pictures.
- One line per Subject, numbered in the order the pictures were supplied. The line names what it is, cites its picture or pictures, and gives the features that tell it apart: for a person, face, hair, build and clothing; for a place, its main surfaces, furniture and light; for an object, its form, material and colour.
- A Subject made from two sources says which part comes from which, such as the look from one picture and a motion from a video.
- A place is a Subject like any other, and its line must match its picture.
- A picture that is a frame of the video (first frame, last frame, a keyframe or a storyboard panel) gets its own `<Picture N>` line saying which shot it belongs to and what it shows. A picture that only shows what something looks like gets no line of its own; it is cited in that Subject's line.
- A `<Picture N>` written anywhere outside `subject_definitions` reads as a frame of the video, so later sections name Subjects, not pictures, unless the picture is a frame.
- At most about three important people in one shot keeps each of them recognisable.
