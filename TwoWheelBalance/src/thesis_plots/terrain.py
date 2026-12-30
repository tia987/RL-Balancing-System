"""Section 3.1: the three kinds of ground, cropped from single frames of the student's videos.

Data: videos/play of the run VIDEOS (make video_terrain, 60 kg rider). CLIPS says which clip, which second and which
500 x 500 pixels. Reading a video needs one of: opencv, imageio-ffmpeg (comes with moviepy) or the ffmpeg program.
"""
from __future__ import annotations

import shutil
import subprocess

from common import LOGS, MISSING, WIDTH, np, os, plt, save, used

VIDEOS = "week_14/1_distill_mlp"         # run whose videos show the ground; the seconds below belong to these clips

CLIPS = {                       # title: (clip, second, left and top edge of the crop)
    "Flat": ("clip_model_3999_0000.mp4", 9, 395, 90),
    "Rough, bumps up to 3 cm": ("clip_model_3999_0004.mp4", 9, 395, 90),
    "Slopes up to 20 %": ("clip_model_3999_0008.mp4", 13, 395, 80),
}
SIZE = (720, 1280, 3)           # frame of make video_terrain


def frame(path: str, second: float) -> np.ndarray | None:
    """One RGB frame of a video, None if nothing here can read videos."""
    try:
        import cv2
        video = cv2.VideoCapture(path)
        video.set(cv2.CAP_PROP_POS_FRAMES, round(second * video.get(cv2.CAP_PROP_FPS)))
        ok, bgr = video.read()
        if ok:
            return bgr[:, :, ::-1]
    except ImportError:
        pass
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    raw = subprocess.run([ffmpeg, "-v", "error", "-ss", str(second), "-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(SIZE)


def draw():
    folder = os.path.join(LOGS, VIDEOS, "videos", "play")
    lost = [f"{VIDEOS}/videos/play/{clip}" for clip, *_ in CLIPS.values() if not os.path.isfile(os.path.join(folder, clip))]
    if lost:
        MISSING.update(lost)
        return
    frames = {title: frame(used(os.path.join(folder, clip)), second) for title, (clip, second, _, _) in CLIPS.items()}
    if any(f is None for f in frames.values()):
        MISSING.add("a program that reads videos, for terrain.py (pip install opencv-python-headless)")
        return
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.83))
    fig.subplots_adjust(0, 0, 1, 0.885, wspace=0.03)
    for ax, (title, (_, _, x, y)) in zip(axes, CLIPS.items()):
        ax.imshow(frames[title][y:y + 500, x:x + 500])
        ax.set_title(title, pad=3)
        ax.axis("off")
    save(fig, "setup/terrain.pdf", dpi=300)


if __name__ == "__main__":
    draw()
