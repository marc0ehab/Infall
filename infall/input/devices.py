"""Keyboard, mouse and gamepad, read once a frame into a RawInput.

Directions here are on the screen (x right, y up). input.bindings turns them into
directions on the plane, using where the camera looks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import glfw

DEADZONE = 0.2


@dataclass
class RawInput:
    move: tuple[float, float] = (0.0, 0.0)        # screen right / up, length 0..1
    aim_stick: tuple[float, float] | None = None  # right stick, screen right / up; None when centred
    cursor: tuple[float, float] | None = None     # mouse, window coordinates from the top-left
    fire: bool = False
    boost: bool = False
    gamepad: bool = False                         # a gamepad was used most recently
    start: bool = False                           # the gamepad's Start button (pause, start a run)
    click: bool = False                           # the left mouse button alone (fire includes it), for menus
    button: bool = False                          # fire's buttons alone: Space, the left mouse button or RT.
                                                  # Not the right stick, so aiming never takes an upgrade
    weapon: bool = False                          # the second weapon's button, held: E, the right mouse button or RB
    back: bool = False                            # the gamepad's Back button, held (the how-it-works overlay;
                                                  # Game.frame counts its presses, as it does Start's)
    confirm: bool = False                         # the gamepad's A button, held (the overlay's show me)


def _stick(x: float, y: float) -> tuple[float, float] | None:
    """A stick with a round dead zone, rescaled so it still reaches 1. y is flipped to point up."""
    m = math.hypot(x, y)
    if m < DEADZONE:
        return None
    k = min((m - DEADZONE) / (1.0 - DEADZONE), 1.0) / m
    return x * k, -y * k


class Devices:
    def __init__(self, window):
        self.window = window
        self.last_cursor = None
        self.using_gamepad = False

    def _key(self, *keys) -> bool:
        return any(glfw.get_key(self.window, k) == glfw.PRESS for k in keys)

    def _gamepad(self):
        for jid in range(glfw.JOYSTICK_1, glfw.JOYSTICK_LAST + 1):
            if glfw.joystick_is_gamepad(jid):
                state = glfw.get_gamepad_state(jid)
                if state:
                    return state
        return None

    def poll(self) -> RawInput:
        mx = float(self._key(glfw.KEY_D, glfw.KEY_RIGHT)) - float(self._key(glfw.KEY_A, glfw.KEY_LEFT))
        my = float(self._key(glfw.KEY_W, glfw.KEY_UP)) - float(self._key(glfw.KEY_S, glfw.KEY_DOWN))
        n = math.hypot(mx, my)
        move = (mx / n, my / n) if n > 0 else (0.0, 0.0)
        click = glfw.get_mouse_button(self.window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
        fire = self._key(glfw.KEY_SPACE) or click
        button = fire
        boost = self._key(glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT)
        weapon = self._key(glfw.KEY_E) or glfw.get_mouse_button(self.window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS

        cursor = glfw.get_cursor_pos(self.window)
        if cursor != self.last_cursor and self.last_cursor is not None:
            self.using_gamepad = False
        self.last_cursor = cursor
        if n > 0 or fire or weapon:
            self.using_gamepad = False

        aim_stick = None
        start = back = confirm = False
        pad = self._gamepad()
        if pad is not None:
            start = bool(pad.buttons[glfw.GAMEPAD_BUTTON_START])
            back = bool(pad.buttons[glfw.GAMEPAD_BUTTON_BACK])
            confirm = bool(pad.buttons[glfw.GAMEPAD_BUTTON_A])
            left = _stick(pad.axes[glfw.GAMEPAD_AXIS_LEFT_X], pad.axes[glfw.GAMEPAD_AXIS_LEFT_Y])
            aim_stick = _stick(pad.axes[glfw.GAMEPAD_AXIS_RIGHT_X], pad.axes[glfw.GAMEPAD_AXIS_RIGHT_Y])
            pad_fire = pad.axes[glfw.GAMEPAD_AXIS_RIGHT_TRIGGER] > 0.0
            pad_weapon = bool(pad.buttons[glfw.GAMEPAD_BUTTON_RIGHT_BUMPER])    # the bumper is the weapon's alone:
                                                                                # it no longer repeats the trigger's fire
            pad_boost = pad.axes[glfw.GAMEPAD_AXIS_LEFT_TRIGGER] > 0.0 or bool(pad.buttons[glfw.GAMEPAD_BUTTON_LEFT_BUMPER])
            b = pad.buttons
            dx = float(b[glfw.GAMEPAD_BUTTON_DPAD_RIGHT]) - float(b[glfw.GAMEPAD_BUTTON_DPAD_LEFT])
            dy = float(b[glfw.GAMEPAD_BUTTON_DPAD_UP]) - float(b[glfw.GAMEPAD_BUTTON_DPAD_DOWN])
            if left is None and (dx or dy):              # the d-pad moves like the stick (and drives menus)
                d = math.hypot(dx, dy)
                left = (dx / d, dy / d)
            if left is not None or aim_stick is not None or pad_fire or pad_boost or pad_weapon or back or confirm:
                self.using_gamepad = True
            if left is not None:
                move = left
            fire = fire or pad_fire or aim_stick is not None   # twin-stick: pushing the right stick fires
            button = button or pad_fire
            boost = boost or pad_boost
            weapon = weapon or pad_weapon
        return RawInput(move=move, aim_stick=aim_stick,
                        cursor=None if self.using_gamepad else cursor,
                        fire=fire, boost=boost, gamepad=self.using_gamepad, start=start, click=click, button=button,
                        weapon=weapon, back=back, confirm=confirm)
