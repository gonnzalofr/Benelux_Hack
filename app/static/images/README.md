Object pictures shown on the tablet, seen from above (like a robot looking down at a table).

- They are simple drawings (SVG, a few hundred bytes each), 1600 x 1000 to match a 16:10 tablet.
  The page stretches each one to fill the screen, so a point in the picture is the same point on the screen.
- Keep the object near the middle: the server may rotate the picture around the screen centre.
- The grab point of each picture is in `app/objects.json` (`grab`, from 0 to 1, top-left origin).
  To add an object: draw or save a picture here, then add one line to `app/objects.json`.
- Real photos work too (small JPGs, under 300 KB): crop them to 16:10 with the object in the middle.
