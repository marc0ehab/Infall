"""Start the game: python -m infall [--fullscreen] [--size WxH] [--plane-size N] [--mute] [--no-music]
[--sound-ms MS] [--sector N] [--boss orbiter|shade|giant] [--weapon pulse|lance] [--tear] [--heat]."""
from __future__ import annotations

import argparse
import sys

from .sim import sectors     # plain Python, no OpenGL: the bosses' names for --boss


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m infall", description="Infall")
    ap.add_argument("--fullscreen", action="store_true", help="fill the main screen at its own resolution")
    ap.add_argument("--size", default="1920x1080", help="render size in a window, e.g. 2560x1440")
    ap.add_argument("--plane-size", type=int, default=4096, help="play-plane texture size (2048 or 4096)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gl-checks", action="store_true",
                    help="check every OpenGL call for errors (slower; for debugging)")
    ap.add_argument("--smoke", type=float, default=0.0, metavar="SECONDS",
                    help="run the real loop in a hidden window for this long, print the status, quit (a test); "
                         "the sound is mixed but never played")
    ap.add_argument("--mute", action="store_true", help="no sound at all")
    ap.add_argument("--no-music", action="store_true", help="the sound effects without the music")
    ap.add_argument("--sound-ms", type=int, default=None, metavar="MS",
                    help="sound card block size in ms (default 20): smaller answers sooner, "
                         "bigger is safer if the sound crackles")
    ap.add_argument("--sector", type=int, default=1, metavar="N",
                    help="start every run at sector N of the campaign (1-4, or more for endless), for trying "
                         "a later sector; such runs set no best score")
    ap.add_argument("--boss", choices=sectors.BOSS_NAMES, default=None,
                    help="start every run at this boss's wave, the last of its sector, with the sector's hazard "
                         "laid out, for trying or showing one at once; such runs set no best score")
    ap.add_argument("--weapon", choices=("pulse", "lance"), default=None,
                    help="start every run with this second weapon, its charges full, for trying one; "
                         "such runs set no best score")
    ap.add_argument("--tear", action="store_true",
                    help="turn the tides' tear on for every run of the campaign, for trying it: the tides pull "
                         "apart an enemy that skims a hole; such runs set no best score")
    ap.add_argument("--heat", action="store_true",
                    help="turn the flare's heat on for every run of the campaign, for trying it: a bright flare "
                         "burns the enemies near the hole; such runs set no best score")
    args = ap.parse_args()
    if args.sound_ms is not None and not 1 <= args.sound_ms <= 200:
        ap.error("--sound-ms must be from 1 to 200")
    if args.sector < 1:
        ap.error("--sector starts at 1")
    if args.boss is not None and args.sector != 1:
        ap.error("--boss starts at its own sector: leave --sector out")
    start_sector = sectors.sector_of_boss(args.boss) if args.boss is not None else args.sector

    import OpenGL
    OpenGL.ERROR_CHECKING = args.gl_checks     # must be set before OpenGL.GL is imported

    import glfw

    from . import settings
    from .app import Game, run, smoke
    from .render.gl import gl_info, open_window
    from .screens import PLAYING, TITLE

    if not glfw.init():
        raise SystemExit("glfw.init() failed")
    sound = None
    try:
        width, height = (int(v) for v in args.size.lower().split("x"))
        hidden = args.smoke > 0
        window = open_window("Infall", width, height, visible=not hidden,
                             fullscreen=args.fullscreen and not hidden)
        if args.fullscreen and not hidden:
            width, height = glfw.get_framebuffer_size(window)
        glfw.swap_interval(0 if hidden else 1)
        print(gl_info())
        if not args.mute:
            from .audio import open_sound
            # a hidden run never opens the sound card, and leaves the music (and its build) out
            sound = open_sound(seed=args.seed, play=not hidden, buffer_ms=args.sound_ms,
                               music=not hidden and not args.no_music)
        # only the real game keeps the title's choices; a smoke run is a test, and leaves them alone
        game = Game(window, width, height, plane_size=args.plane_size, seed=args.seed,
                    start_state=PLAYING if hidden else TITLE, sound=sound,
                    settings_path=None if hidden else settings.PATH, start_sector=start_sector, weapon=args.weapon,
                    tear=args.tear, heat=args.heat, start_at_boss=args.boss is not None)
        if args.boss is not None:
            print(f"every run starts at the {args.boss}'s wave, wave {sectors.first_wave(start_sector + 1) - 1} "
                  f"of sector {start_sector}, {sectors.at(start_sector).name}; these runs set no best score")
        elif args.sector > 1:
            print(f"every run starts at sector {args.sector}, {sectors.at(args.sector).name} "
                  f"(wave {sectors.first_wave(args.sector)}); these runs set no best score")
        if args.weapon is not None:
            print(f"every run starts with the {args.weapon}; these runs set no best score")
        if args.tear or args.heat:
            rules = " and ".join(name for name, on in (("the tides' tear", args.tear), ("the flare's heat", args.heat)) if on)
            print(f"every run of the campaign has {rules} on; these runs set no best score")
        if hidden:
            smoke(window, game, args.smoke)
        else:
            run(window, game)
    finally:
        if sound is not None:
            sound.close()
        glfw.terminate()


if __name__ == "__main__":
    sys.exit(main())
