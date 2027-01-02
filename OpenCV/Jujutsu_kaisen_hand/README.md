<div align="center">

<img src="assets/hero.png" alt="Domain Expansion" width="100%" />

# Domain Expansion

**Make a hand sign in front of your webcam and the world cracks open.**

A real-time Jujutsu Kaisen effect built with Python, MediaPipe and OpenCV.
No game engine, no video files, no CGI. Every ring, particle and flame is
drawn in code, live, at 30 frames per second.

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-HandLandmarker-0097A7)
![License](https://img.shields.io/badge/license-MIT-7BE0AD)

</div>

---

## What it does

You sit in front of the camera and make the hand sign. The program recognises
it, and the frame turns into a domain: the room darkens, a circle of energy
expands from your hands, rings and particles fill the screen, and the name of
the technique fades in. Eight seconds later it collapses and the camera comes
back.

It works on a normal laptop webcam. Nothing is uploaded anywhere.

<div align="center">
<img src="assets/domain-void.png" width="80%" alt="Unlimited Void" />
</div>

---

## How it works

<div align="center">
<img src="assets/pipeline.png" width="100%" alt="Pipeline" />
</div>

1. **Capture.** OpenCV reads the webcam at 30 fps and flips the frame so it
   behaves like a mirror.
2. **Track.** MediaPipe HandLandmarker returns 21 landmarks per hand, in
   normalised coordinates, so distance from the camera does not matter.
3. **Recognise.** The landmarks are turned into finger states and angles. The
   sign has to hold for five frames before it counts, so a stray frame cannot
   trigger anything.
4. **Animate.** A single timeline object drives the whole sequence from one
   clock, so the effect can be sped up, slowed down, or recorded frame by frame.
5. **Draw.** Rings, particles, bloom, chromatic aberration, camera shake and a
   vignette, all written with OpenCV and numpy.

---

## Three domains

| | Technique | Palette | What it feels like |
|---|---|---|---|
| <img src="assets/domain-void.png" width="220"> | **Unlimited Void** | black, white, ice blue | silence, stars, infinite distance |
| <img src="assets/domain-shrine.png" width="220"> | **Malevolent Shrine** | black, blood red, ember | heat, a shrine on the horizon, embers rising |
| <img src="assets/domain-garden.png" width="220"> | **Chimera Shadow Garden** | purple, black, violet light | shadows rising from the floor, a moon behind you |

Switch between them live with the **D** key.

---

## Controls

| Key | Action |
|:---:|---|
| `Space` | Trigger the domain manually (handy while recording) |
| `D` | Cycle between the three domains |
| `R` | Start / stop recording to `domain.mp4` |
| `S` | Save the current frame as a PNG |
| `Q` / `Esc` | Quit and release the camera |

---

## Install and run

```bash
pip install opencv-python mediapipe numpy pygame
python main.py
```

Record a clip without a camera:

```bash
python main.py --demo
```

The first run downloads the MediaPipe hand model once, then everything works
offline.

> **Note on MediaPipe versions.** MediaPipe 1.5 removed the old
> `mp.solutions` API. If your build uses it, drop `mp_compat.py` next to
> `main.py` and add `import mp_compat` as the first import. It rebuilds the old
> interface on top of the new Tasks API.

---

## Project layout

```
domain-expansion/
├── main.py          # entry point, argument parsing, the frame loop
├── tracker.py       # MediaPipe hands and face
├── effects.py       # rings, particles, bloom, shake, timeline
├── domains.py       # the three palettes and their timings
├── recorder.py      # video writer
├── mp_compat.py     # old MediaPipe API shim (optional)
└── assets/          # images used by this README
```

---

## Tuning the look

Every colour, duration and particle count lives in `domains.py`, so the look
can be changed without touching the logic:

```python
UNLIMITED_VOID = {
    "primary":   (235, 240, 255),
    "secondary": (150, 200, 255),
    "rings":     14,
    "particles": 900,
    "charge":    1.2,
    "expand":    1.4,
    "hold":      3.9,
    "collapse":  1.5,
}
```

---

## Recording tips

- Stand about a metre from the camera with a plain wall behind you.
- One warm light from the side makes the silhouette read better.
- Hold the sign for half a second, then let go. The effect owns the frame.
- Press `R`, do the sequence twice, press `R` again. The second take is always
  better.

---

## Roadmap

- [ ] A fourth domain
- [ ] Sound design per technique
- [ ] Two-hand signs
- [ ] A shader version for smoother particles

---

<div align="center">

*Fan project, made for learning. Jujutsu Kaisen is created by Gege Akutami and
belongs to Shueisha and the JJK Project. No official artwork is included in
this repository; the images above are original renders made with the project's
own drawing code.*

</div>
