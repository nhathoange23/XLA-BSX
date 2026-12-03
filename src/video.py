"""Đọc và lấy mẫu khung hình từ video cục bộ."""

from math import isfinite


def iter_video_frames(path, sample_rate):
    """Yield ảnh BGR, chỉ số khung, FPS và tổng số khung. Mức 0 đọc mọi khung."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError('Không mở được video. Hãy thử tệp MP4 mã hóa H.264.')
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = fps if isfinite(fps) and fps > 0 else None
        frame_count = frame_count if isfinite(frame_count) and frame_count > 0 else None
        step = max(1.0, fps / sample_rate) if sample_rate and fps else 1.0
        next_frame = 0.0
        index = 0
        while capture.grab():
            if index >= round(next_frame):
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f'Không đọc được khung hình {index + 1}.')
                yield frame, index, fps, frame_count
                next_frame += step
            index += 1
    finally:
        capture.release()
