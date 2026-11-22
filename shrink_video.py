"""Shrink a video to what TRIBE v2 actually reads: 16 fps, 256 px short side, H.264.

python shrink_video.py "C:/Users/me/Downloads/Urban_walk.mp4"
python shrink_video.py in.mp4 data/videos/out.mp4 --crf 20

Needs ffmpeg on PATH, or `pip install imageio-ffmpeg`.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

FPS = 16  # V-JEPA2 reads 64 frames per 4 s clip
SIDE = 256  # V-JEPA2 input size


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found. Install it or run: pip install imageio-ffmpeg")


def shrink(src, dst, crf=18):
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise SystemExit("Output would overwrite the input. Give another output path.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Short side to 256, aspect ratio kept, even dimensions for H.264.
    scale = f"scale='if(lt(iw,ih),{SIDE},-2)':'if(lt(iw,ih),-2,{SIDE})':flags=lanczos"
    cmd = [
        ffmpeg_exe(), "-y", "-v", "error", "-stats", "-i", str(src),
        "-vf", f"fps={FPS},{scale}",
        "-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k",  # kept for visual+audio mode, ignored if no audio
        "-map_metadata", "-1",  # drop GPS, device and date tags
        "-movflags", "+faststart", str(dst),
    ]
    subprocess.run(cmd, check=True)
    mb = lambda p: p.stat().st_size / 2**20
    print(f"{src.name}: {mb(src):.1f} MB -> {dst}: {mb(dst):.1f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src")
    p.add_argument("dst", nargs="?", help="default: data/videos/<name>.mp4")
    p.add_argument("--crf", type=int, default=18, help="quality, lower is better (default 18)")
    a = p.parse_args()
    shrink(a.src, a.dst or Path("data/videos") / (Path(a.src).stem + ".mp4"), a.crf)
