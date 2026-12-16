"""Drawing helpers for the annotated videos."""
import cv2


def draw_text(frame, text, x, y, colour, scale=0.4):
    """Write text on a dark plate with its bottom-left corner at (x, y).

    A plate rather than an outline: footage swings between sunlit road and deep
    shade, and OpenCV spaces thick and thin letters differently, so they blur.
    """
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(y, h + base)  # keep labels of boxes at the top edge on screen
    cv2.rectangle(frame, (x, y - h - base), (x + w + 2, y), (25, 25, 25), -1)
    cv2.putText(frame, text, (x + 1, y - base // 2 - 1), cv2.FONT_HERSHEY_SIMPLEX, scale,
                colour, 1, cv2.LINE_AA)
