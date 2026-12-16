"""Reading and writing video."""
import cv2
import imageio_ffmpeg


def read_frames(path):
    """Yield BGR frames one at a time, so long clips never sit in memory."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def video_info(path):
    """Return (width, height, fps, frame_count) from the file header."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    props = (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
             cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT)
    width, height, fps, count = (cap.get(p) for p in props)
    cap.release()
    return int(width), int(height), fps, int(count)


class VideoWriter:
    """H.264 writer.

    OpenCV's own writer falls back to the old mp4v codec on most installs, which
    browsers will not play, so frames are piped to the ffmpeg from imageio-ffmpeg.
    """

    def __init__(self, path, size, fps, crf):
        self._pipe = imageio_ffmpeg.write_frames(
            str(path), size, pix_fmt_in="bgr24", fps=fps, codec="libx264",
            quality=None, macro_block_size=1,
            output_params=["-crf", str(crf), "-movflags", "+faststart"])
        self._pipe.send(None)  # start ffmpeg

    def write(self, frame):
        self._pipe.send(frame.tobytes())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._pipe.close()
