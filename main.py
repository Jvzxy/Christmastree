"""main.py - ASCII Christmas tree wallpaper.

  python main.py                       live, fullscreen (ESC / Q to quit)
  python main.py --windowed            live, in a window
  python main.py --png tree.png        one still frame -> normal desktop wallpaper
  python main.py --mp4 tree.mp4        seamless looping video (pip install imageio-ffmpeg)
  python main.py --gif tree.gif        seamless looping GIF (big files, use small --size)

Handy options: --size 2560x1440  --shift 0.15 (move tree right, clear of icons)  --no-people
               --caption "@jvzxy.ascii"  --no-hud  --font-size 14  --loop 24
"""
import argparse
import shutil
import subprocess
import sys
import time

from PIL import Image

from render import Renderer


def parse_size(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def export_png(r, path, t):
    r.render_image(t).save(path)
    print(f"saved {path}  ({r.W}x{r.H}, {r.cols}x{r.rows} characters)")


def progress(i, n):
    sys.stdout.write(f"\r  frame {i + 1}/{n}")
    sys.stdout.flush()


def export_gif(r, path, fps):
    n = int(r.loop * fps)
    frames = []
    for i in range(n):
        img = r.render_image(i / fps)
        frames.append(img.quantize(colors=128, method=Image.Quantize.MEDIANCUT,
                                   dither=Image.Dither.NONE))
        progress(i, n)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=round(1000 / fps),
                   loop=0, optimize=False)
    print(f"\nsaved {path}")


def find_ffmpeg():
    """System ffmpeg if there is one, otherwise the copy bundled in `pip install imageio-ffmpeg`."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def export_mp4(r, path, fps):
    exe = find_ffmpeg()
    if not exe:
        sys.exit("MP4 export needs ffmpeg. Easiest fix:\n\n    pip install imageio-ffmpeg\n\n"
                 "then run the same command again. (Or use --gif / --png, which need nothing extra.)")
    n = int(r.loop * fps)
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{r.W}x{r.H}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
           "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(n):
            proc.stdin.write(r.render_image(i / fps).tobytes())
            progress(i, n)
        proc.stdin.close()
    except BrokenPipeError:
        sys.exit("\nffmpeg stopped unexpectedly (see its message above).")
    proc.wait()
    print(f"\nsaved {path}")


def run_live(args):
    try:
        import pygame
    except ImportError:
        sys.exit("Live mode needs pygame:  pip install pygame\n"
                 "(or export a --png / --mp4 instead)")
    pygame.init()
    fullscreen = not args.windowed
    if fullscreen:
        info = pygame.display.Info()
        w, h = info.current_w, info.current_h
        screen = pygame.display.set_mode((w, h), pygame.FULLSCREEN)
        pygame.mouse.set_visible(False)
    else:
        w, h = parse_size(args.size or "1280x720")
        screen = pygame.display.set_mode((w, h))
    pygame.display.set_caption("ASCII Christmas")

    r = Renderer(w, h, args.font_size, args.font, args.seed, args.caption, args.loop,
                 args.shift, not args.no_hud, people=not args.no_people)
    clock = pygame.time.Clock()
    t0 = time.perf_counter()
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_q):
                running = False
        img = r.render_image(time.perf_counter() - t0)
        screen.blit(pygame.image.frombuffer(img.tobytes(), img.size, "RGB"), (0, 0))
        pygame.display.flip()
        clock.tick(args.fps)
    pygame.quit()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--png", metavar="FILE", help="save one frame as an image and exit")
    ap.add_argument("--gif", metavar="FILE", help="save a looping GIF and exit")
    ap.add_argument("--mp4", metavar="FILE", help="save a looping MP4 and exit (needs ffmpeg)")
    ap.add_argument("--windowed", action="store_true", help="live mode in a window, not fullscreen")
    ap.add_argument("--size", help="WIDTHxHEIGHT (exports default to 1920x1080)")
    ap.add_argument("--fps", type=int, help="frames per second (live 30, mp4 30, gif 12)")
    ap.add_argument("--t", type=float, default=9.1, help="time in seconds for --png")
    ap.add_argument("--loop", type=float, default=24.0, help="seconds per full turn / loop")
    ap.add_argument("--shift", type=float, default=0.0,
                    help="move the tree sideways as a fraction of the width (e.g. 0.15)")
    ap.add_argument("--caption", default="@jvzxy.ascii", help="small text bottom-left")
    ap.add_argument("--no-hud", action="store_true", help="hide the little text overlays")
    ap.add_argument("--no-people", action="store_true", help="just the tree, no visitors")
    ap.add_argument("--font-size", type=int, help="pixels; bigger = chunkier characters")
    ap.add_argument("--font", help="path to a .ttf monospace font")
    ap.add_argument("--seed", type=int, default=7, help="changes ornament / star placement")
    args = ap.parse_args()

    exporting = args.png or args.gif or args.mp4
    if not exporting:
        args.fps = args.fps or 30
        return run_live(args)

    w, h = parse_size(args.size or "1920x1080")
    w, h = w - w % 2, h - h % 2                                   # video wants even sizes
    r = Renderer(w, h, args.font_size, args.font, args.seed, args.caption, args.loop,
                 args.shift, not args.no_hud, people=not args.no_people)
    if args.png:
        export_png(r, args.png, args.t)
    if args.gif:
        export_gif(r, args.gif, args.fps or 12)
    if args.mp4:
        export_mp4(r, args.mp4, args.fps or 30)


if __name__ == "__main__":
    main()
