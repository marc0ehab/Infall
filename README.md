# Infall

Infall is an arcade space shooter set around a black hole that is drawn live. Every pixel's light is traced as it bends past the hole, so the stars, the glowing accretion disk and the ships themselves are all seen through its lens. Gravity is the main mechanic: slingshot round the hole, lure enemies over its edge, and survive as it grows with every wave.

It was made as the course project for ECE4701 Computer Graphics.

![Sector 3: the pulsar's beam bends into the hole as the ship fires](media/infall.jpg)

## The game
- **A campaign of four sectors,** five waves each, around one growing hole: the quiet hole; the debris belt, with its boss, the Orbiter; the pulsar, whose beam sweeps the arena, with its boss, the Shade; and a companion hole, with its boss, the Giant. Clearing sector 4 wins the campaign.
- **Endless mode** goes round the sectors again, harder each time, for a high score.
- **Your ship** has guns and a boost, and after sector 1 one second weapon: the shove pulse or the light lance. Between sectors you pick an upgrade.
- **Four difficulty levels** (Cadet, Pilot, Veteran, Event Horizon) and **five ship styles**, chosen on the title screen.
- **A how-it-works overlay** (I or Tab) pauses the game and explains each technique on 24 pages, with markers on the frozen frame.

## Gameplay
Clips from one run of the campaign, played by the autopilot the tests use, with the ship set so it can't be destroyed. The `media` folder is only for this page: the game itself loads no image files.

<table>
<tr>
<td><img src="media/title.webp" width="360" alt="The title screen, then a run begins"><br>The title screen, then a run begins.</td>
<td><img src="media/sector-1.webp" width="360" alt="Sector 1: flying round the hole and shooting"><br>Sector 1: slinging round the hole and shooting. After each wave the hole grows.</td>
</tr>
<tr>
<td><img src="media/debris-belt.webp" width="360" alt="Sector 2: the debris belt"><br>Sector 2: a belt of rocks orbits the hole.</td>
<td><img src="media/orbiter-falls.webp" width="360" alt="The Orbiter falls in"><br>The Orbiter falls in, an upgrade is picked, and sector 2 is clear.</td>
</tr>
<tr>
<td><img src="media/pulsar-beam.webp" width="360" alt="Sector 3: the pulsar's beam"><br>Sector 3: the pulsar's beam sweeps the arena, bent round the hole like all light.</td>
<td><img src="media/two-holes.webp" width="360" alt="Sector 4: two black holes and the Giant"><br>Sector 4: a second, smaller hole circles the first. The gold disc is the Giant.</td>
</tr>
<tr>
<td><img src="media/overlay.webp" width="360" alt="The how-it-works overlay"><br>The how-it-works overlay marks each technique on the paused frame.</td>
<td><img src="media/finale.webp" width="360" alt="The Giant breaks up and the campaign is won"><br>The Giant breaks up, and the campaign is won.</td>
</tr>
</table>

## Specifications
| | |
|---|---|
| Language | Python 3.14 |
| Graphics | OpenGL 3.3 core profile with GLSL 330 shaders, written by hand: no game engine |
| Window and input | GLFW: keyboard, mouse and gamepad |
| Sound | made from code at start-up (48 kHz stereo) and mixed in real time, played through miniaudio |
| Assets | none: the sky, the sprites, the font, the sounds and the music are all made from code |
| Simulation | 120 fixed steps a second (velocity Verlet); the same seed always plays the same run |
| Window | 1920×1080 by default, or full screen |
| Performance budget | 5 ms of GPU a frame at 2560×1440, and 3 ms a simulation step. A busy frame takes about 2.8 ms, and 3.9 ms at most with the companion hole in |
| Tested on | Windows 11 with an NVIDIA RTX 5070 Laptop GPU |
| Tests | 1,097 unit tests |

## Running it
You need Python 3.14 and a GPU with OpenGL 3.3. On Windows, from this folder:

```
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m infall
```

The first two lines are needed once. On a laptop with both Intel graphics and an NVIDIA card, the game asks for the NVIDIA card. Some options:
- `--fullscreen` fills the screen.
- `--mute` turns the sound off, and `--no-music` leaves out only the music.
- `--sector 3` starts every run at sector 3, and `--weapon lance` (or `pulse`) starts it with that weapon. Such runs set no best score.
- `--boss giant` (or `orbiter`, `shade`) starts every run at that boss's wave, with its sector's hazard, to show it at once. These runs set no best score either.
- `--tear` and `--heat` turn on two optional rules, both off by default: the tides tear apart enemies that pass too close to a hole, and the disk's flares burn the enemies near it.

The first start builds the music, in about 5 s, and keeps it in `cache\`. The game saves your mode, difficulty, ship and volumes in `settings.json`. Git ignores both.

## Controls
| Key, mouse or pad | Does |
|---|---|
| WASD or arrows, left stick | thrust |
| mouse, right stick | aim: through the lens, at what you see |
| left mouse, Space, right trigger | fire |
| E, right mouse, RB | the second weapon |
| Shift, left trigger, LB | boost |
| 1 / 2 / 3, or a click | take a card between sectors |
| Esc, P, gamepad Start | pause; Q while paused goes back to the title |
| I, Tab, gamepad Back | the how-it-works overlay |
| M | sound on or off |
| scroll, PgUp / PgDn | the camera's distance and tilt |
| F, V | the flight model (orbital, arcade, newtonian) and the camera (north-up or chase) |
| G, R | a grid that shows the lens bending the plane, and guide rings |
| F1 | prints every key |

N turns the waves off for a sandbox, where 1 to 7 bring in each enemy and boss, 8 and 9 arm either weapon, and [ and ] change the hole's size.

## Built with
- **Python 3.14** and **numpy**: the simulation, the light-bending maths the shader shares, and every sound.
- **PyOpenGL** and **GLSL**: all the drawing, in OpenGL 3.3 core.
- **GLFW** (the `glfw` package): the window, keyboard, mouse and gamepad.
- **PyGLM**: the camera's vectors and matrices.
- **miniaudio**: the sound card, with cffi and pycparser.
- **Pillow**: saving screenshots (F12).
- Python's **unittest**: the tests.

The exact versions are pinned in `requirements.txt`.

## How it works
Each section has a page in the game's overlay.

### The black hole
Every pixel's ray is traced back from the camera in the fragment shader, bent by the hole's pull, in small steps near it. A ray that falls in stays black: that is the shadow. The photon ring is light that circled the hole before it got away. Where a ray crosses the accretion disk it picks up the gas's light, and gas coming toward you is bluer and far brighter. What falls in lights a flare at the disk's inner edge, which the orbit shears into an arc.

### The deep sky
The galaxy, its dust and its clouds are painted with noise once, at start-up, into a cube map, so a ray needs one lookup. The stars are worked out per pixel, so they stay sharp where the lens magnifies them.

### The camera's finish
The frame is drawn in HDR, where light can be brighter than white. Bloom halves the frame six times and builds it back up. Then come streaks, a vignette, ACES tone mapping, a colour grade and film grain.

### Game objects seen through the lens
The game is drawn from above into one plane texture. A ray looks it up where it crosses the plane, so the ships bend like the disk, and the mouse aims down the same bent ray.

### Signed-distance sprites
There are no images. Each sprite's fragment shader works out its distance to a shape's edge: edges are smoothed over one pixel, and the distance outside the shape gives the glow.

### Ship styles
Five looks, Kestrel, Manta, Lance, Halo and Corsair, with one hitbox and one handling, so none is easier. Each is a list of signed-distance parts drawn over each other, and thrust brightens its engines.

### Text and the HUD
There is no font file: each letter is a few straight strokes, drawn as capsules. The HUD goes on after the finish, a dark backing first (MIN blending) and then the light (MAX), so where strokes overlap they don't bead.

### Particles
Sparks live in fixed numpy arrays and fall under the hole's gravity.

### Trails and kill effects
The engine trail is a ribbon of flat-ended pieces that fade into each other, so no beads show at the joints. The effects have their own random numbers and only read the world, so they can't change a game.

### The playing area
Two arms of gas spiral in, each a logarithmic spiral, and 140 specks of dust ride exact circular orbits. The arena's edge, 60 units out, lights up where the ship presses past it.

### The ripple
When the hole grows, a ring of gravitational waves spreads at 30 units a second. The shader moves where each ray looks up the plane: out ahead of the crest and back behind it.

### The shock wave
The pulse's burst pushes the plane's picture out round its front, by 1 unit at most, inside the black-hole pass itself, so the hole's lens bends the wave as it bends everything else.

### Sound from numbers
There are no sound files: numpy builds every sound at start-up, in about a second. Pitches glide because an oscillator's phase is the running sum of its frequency, and noise is shaped in bands with the FFT. Every note is in D minor pentatonic, so a sound fits whatever bar of the music it lands on. The big moments ring on in stereo rooms, made by convolution. The mixer pans each sound to where it happened and keeps the sum under full scale with a soft limiter.

### The music
Organ and choir over a low D, from wavetables: an 80-second loop of eight chords, made from numbers too. A process of its own builds it once and keeps it on disk. Layers join as the waves rise, and it swells at each wave's end.

### Gravity
Paczyński–Wiita gravity, Φ = −GM/(r − r_s): Newton's far out, but, as round a real black hole, no circular orbit is stable inside 3 r_s. The world takes 120 steps a second with velocity Verlet. A push straight at the hole can't change your angular momentum.

### Difficulty levels
Four levels share one table. Each sets the ships and the hull, and factors for the enemies per wave, their speed, the gunners' fire, how much the hole grows and the score.

### Sectors
Four sectors of five waves: the quiet hole, the debris belt, the pulsar and the companion. All of it is worked out from the wave's number, so a run repeats step for step.

### The debris belt
Twelve rocks share one orbit, 34 units out. As the hole grows, real debris would spiral in, so a gentle push, a game rule, herds each rock back to its own radius. Shots break rocks into fragments.

### The Orbiter and the innermost stable orbit
Inside 3 r_s no circular orbit is stable: a nudge grows and the body falls. Each hit knocks the Orbiter's orbit lower. Below the gold ring at 3 r_s its engines give out, and the hole takes it.

### The pulsar's beam
Every 12 to 15 s, after 2 s of warning, a band of light from beyond the wall sweeps the arena. Each of its rays is bent by the shader's own rule, so it burns where the bending bunches its light, and a lane behind the hole stays dark.

### The Shade and the hole's shadow
Light aimed within 2.6 r_s of the centre falls in, so no sweep reaches the lane behind the hole. The Shade hides there, because only the beam burns its shield off: knock it out into the light, then shoot.

### The companion
A smaller hole circles the first. Bodies feel both pulls, and each ray bends round both: its angular momentum about each hole is worked out again after every step.

### Tides on every body
A body's near side is pulled harder than its far side, so it is stretched along the line to the hole and squeezed across it. Every body is drawn that way, as a look. With `--tear`, the tides tear apart enemies that pass too close.

### The Giant and the tides
Sector 4's boss: a hulk ringed with ten gold plates, on a long orbit. Near the holes the tides tear its plates off for real, a few on each pass, and every plate lost lets more of each hit through to its core.

### Upgrades
Between sectors you pick one of three: twin guns, rapid fire, heavy shots, long shots, armour or the afterburner. An upgrade is a factor the world holds, and the pick reaches the world as an action, so a run still repeats.

### The difficulty curve and endless
A wave is a threat budget: a drone costs 1, a brute 8. Each sector steps the budget back, so its new hazard is learnt under less fire. Endless keeps climbing after sector 4.

### The second weapons
The shove pulse pushes every enemy within 9 units away; close to the hole, a shove toward it sends an enemy in. The light lance's path is light's own path past the hole, traced each step by the shader's rule: aimed just past the shadow, it wraps round the hole.

### The how-it-works overlay
The overlay only reads the game. A marker is the pixel whose bent ray lands on the thing it marks. It is found by searching from the straight projection, which is wrong near the hole.

## Tests
```
.venv\Scripts\python.exe -m unittest discover -s tests
```
1,097 tests, in about four minutes. They need no window or GPU, and they never open a sound card. One of them checks that every heading under "How it works" above has a page in the overlay.

## Layout
| Path | What |
|---|---|
| `infall/sim/` | the simulation, with no OpenGL: the world, gravity, enemies, waves, sectors, bosses and weapons |
| `infall/render/` | the drawing: the black-hole pass, sprites, effects, the HUD and the stroke font, with the GLSL in `shaders/` |
| `infall/audio/` | the sounds, the music and the mixer |
| `infall/input/` | keyboard, mouse and gamepad |
| `infall/app.py`, `screens.py`, `overlay.py` | the game loop, the screens and the overlay |
| `tests/` | the unit tests |

## License
All rights reserved. You may download Infall, run it and change it for your own use, privately, on computers you own or control. Sharing it in any form, changed or not, is not allowed. The full terms are in [LICENSE](LICENSE).
