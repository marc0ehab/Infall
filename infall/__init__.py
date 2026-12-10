"""Infall: an arcade space shooter around a black hole that is drawn live.

The game lives on the plane y = 0 around a black hole at the origin. Its parts:

- `infall.sim`: the simulation (no OpenGL, no windows): gravity, entity pools, the world.
- `infall.render`: everything that draws: the black-hole pass, the play plane, text.
- `infall.input`: keyboard, mouse and gamepad.

Units, axes and the interfaces between the parts are in docs/interfaces.md.
"""
