import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.yolo_detector import predict_frame


ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / 'License Plate Detection Dataset' / 'images' / 'test' / 'boderngoaigiao1.jpg'
MODEL_ERRORS = (ValueError, OSError, ImportError, RuntimeError)


@st.cache_resource
def load_detector():
    from src.yolo_detector import load_detector as load_yolo

    return load_yolo()


def show_video(upload, model, config, sample_rate):
    from src.video import iter_video_frames

    preview = st.empty()
    progress = st.progress(0, text='Đang mở video…')
    processed = 0
    frames_with_plates = 0
    with TemporaryDirectory(prefix='xla_video_') as temporary:
        path = Path(temporary) / ('input' + Path(upload.name).suffix.lower())
        upload.seek(0)
        with path.open('wb') as file:
            shutil.copyfileobj(upload, file)
        with closing(iter_video_frames(path, sample_rate)) as frames:
            for frame, index, fps, frame_count in frames:
                result = predict_frame(frame, model, config)
                count = len(result.boxes) if result.boxes is not None else 0
                processed += 1
                frames_with_plates += int(count > 0)
                timestamp = f'{index / fps:.1f} giây' if fps else f'Khung {index + 1}'
                preview.image(
                    result.plot(), channels='BGR',
                    caption=f'{timestamp} · {count} biển phát hiện',
                )
                percent = min(1.0, (index + 1) / frame_count) if frame_count else 0.0
                progress.progress(percent, text=f'Đã xử lý {processed} khung hình')
        if not processed:
            raise ValueError('Video không có khung hình đọc được.')

    progress.progress(1.0, text='Đã xử lý xong video')
    st.success(f'Phát hiện biển ở {frames_with_plates}/{processed} khung hình đã xử lý.')


def select_upload():
    st.session_state['sample_selected'] = False


def main():
    st.set_page_config(page_title="Nhận diện biển số xe")
    st.title("Nhận diện biển số xe cho bãi gửi xe")

    mode = st.radio('Nguồn đầu vào', ['Ảnh', 'Video'], horizontal=True)
    if mode == 'Video':
        video = st.file_uploader('Video xe ra vào', type=['mp4', 'mov', 'avi', 'mkv', 'webm'])
        sample_rate = st.selectbox(
            'Tần suất phân tích', [3, 5, 10, 0],
            format_func=lambda rate: f'{rate} khung/giây' if rate else 'Mọi khung hình',
        )
        if video is not None and st.button('Bắt đầu nhận diện', type='primary'):
            try:
                model, config = load_detector()
                show_video(video, model, config, sample_rate)
            except MODEL_ERRORS as error:
                st.error(f'Không xử lý được video. {error}')
        return

    upload = st.file_uploader(
        'Ảnh xe', type=['jpg', 'jpeg', 'png', 'webp'], on_change=select_upload,
    )
    if SAMPLE.is_file() and st.button('Thử ảnh mẫu'):
        st.session_state['sample_selected'] = True
    source = SAMPLE if st.session_state.get('sample_selected') else upload
    if source is None:
        return

    try:
        with Image.open(source) as image:
            photo = ImageOps.exif_transpose(image).convert('RGB')
    except (UnidentifiedImageError, OSError):
        st.error('Không đọc được ảnh. Hãy chọn một ảnh JPG, PNG hoặc WebP hợp lệ.')
        return

    try:
        model, config = load_detector()
        with st.spinner('Đang tìm biển số…'):
            frame = np.ascontiguousarray(np.asarray(photo)[..., ::-1])
            result = predict_frame(frame, model, config)
    except MODEL_ERRORS as error:
        st.error(f'Không xử lý được ảnh. {error}')
        return

    if result.boxes is None or len(result.boxes) == 0:
        st.image(photo)
        st.info('Không tìm thấy vùng biển số trong ảnh.')
        return

    st.image(result.plot(), channels='BGR', caption='Vị trí biển số')
    for index, (box, score) in enumerate(zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()), 1):
        crop = photo.crop(tuple(map(round, box)))
        st.image(crop, caption=f'Biển {index} · Độ tin cậy phát hiện {score:.1%}')


if __name__ == '__main__':
    main()
