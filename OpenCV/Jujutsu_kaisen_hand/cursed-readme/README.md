<div align="center">

<img src="assets/hero.jpg" alt="Cursed Energy" width="100%" />

# Cursed Energy

**Your fists, lit up with cursed energy, live on the webcam.**

A real-time Jujutsu Kaisen effect in Python. MediaPipe finds your hands,
OpenCV paints saturated cyan flame around each fist with a hard black
outline, and the whole thing runs at 30 frames per second on a normal laptop.

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-HandLandmarker-0097A7)
![License](https://img.shields.io/badge/license-MIT-22C55E)

</div>

---

## What it does

Point the camera at yourself, close your fists, and the cursed energy lights up
around them. Move, punch, hold your hands still: the flame follows the hand,
breathes while you hold it, and burns harder when you move fast.

It is a filter, not a video. Nothing is pre-rendered and nothing is uploaded:
every frame is drawn from scratch while the camera runs.

<div align="center">
<img src="assets/cursed-energy-flame.jpg" width="78%" alt="Cursed energy around a fist" />
</div>

---

## The look, and why it works

Most webcam "energy" filters fail because they blur a coloured circle over the
hand. The anime does the opposite: flat, saturated colour with a hard black
outline, so the energy reads as ink on top of the world.

Four rules make the difference:

1. **Shape.** The flame is built from tongues, not circles. Each tongue starts
   wide at the fist, sways as it rises, and tapers to a point.
2. **Flat colour bands.** Deep cyan, then core cyan, then a small white hot
   centre. No smooth gradient inside a band.
3. **A hard black outline.** Find the contours of the flame mask and draw them
   in black. This single step is what makes it look drawn instead of filtered.
4. **Glow outside the line only.** The soft glow sits behind the outline, never
   over it, so the silhouette stays crisp.

<div align="center">
<img src="assets/colour-bands.png" width="100%" alt="Colour bands" />
</div>

---

## How it works

```
webcam frame
   └─ MediaPipe HandLandmarker  →  21 landmarks per hand
        └─ fist test             →  is the hand closed?
             └─ flame mask       →  tongues rising from the knuckles
                  ├─ colour bands + white core
                  ├─ black contour outline
                  └─ glow behind the outline
                       └─ composite back onto the frame
```

The fist test compares each fingertip's distance from the wrist with its middle
joint's distance. When most fingers are curled, the hand counts as a fist and
the energy switches on. That keeps the effect tied to a real gesture instead of
showing up on every open hand.

---

## Controls

| Key | Action |
|:---:|---|
| `Q` / `Esc` | Quit and release the camera |
| `S` | Save the current frame |
| `R` | Start / stop recording |

*(If your build maps different keys, edit this table to match it.)*

---

## Install and run

```bash
pip install opencv-python mediapipe numpy
python main.py
```

The first run downloads the MediaPipe hand model once. After that everything
works offline.

> **MediaPipe 1.5 note.** The old `mp.solutions` API was removed in MediaPipe
> 1.5. If your code still calls it, add `mp_compat.py` next to `main.py` and put
> `import mp_compat` as the first import. It rebuilds the old interface on top
> of the new Tasks API.

---

## Tuning

Everything worth changing is a number, kept in one place:

| Setting | What it does |
|---|---|
| `CORE_COLOUR` | the white hot centre of the flame |
| `MID_COLOUR` | the saturated cyan body |
| `OUTER_COLOUR` | the dark rim colour |
| `OUTLINE_WIDTH` | thickness of the black line, 3 to 6 reads best |
| `TONGUE_COUNT` | how many flame tongues per fist |
| `TONGUE_HEIGHT` | how far the energy reaches up the arm |
| `GLOW_STRENGTH` | how much light spills onto the room |
| `MOTION_GAIN` | how much a fast punch grows the flame |

Start with the outline at 4 and the glow at 0.5. If it looks like a sticker,
the outline is too thin. If it looks like fog, the glow is too strong.

---

## Tips for a good shot

- One warm light from the side, and a wall behind you, not a window.
- Keep your hands inside the frame, roughly at chest height.
- Close the fist fully before you expect the energy: the gesture has to be
  clear for a frame or two.
- Record with `R` and do the move twice. The second take is always better.
- For a thumbnail, save a still with `S` while the flame is at its biggest.

---

## Notes

- Built with Python, OpenCV and MediaPipe. No GPU and no model training.
- The flame is drawn procedurally, so the palette can be changed in one line.
- Fan project, made for learning. Jujutsu Kaisen is created by Gege Akutami
  and belongs to Shueisha and the JJK Project. The two screenshots above are
  included only as a visual reference for the effect.

---

<div align="center">

*Close your fist. Let it burn.*

</div>
