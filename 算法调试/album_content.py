"""Local, multi-crop content comparison of finalists. No faces are required."""
from functools import lru_cache
import hashlib
import logging
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

import av
import numpy as np
import onnxruntime as ort

from vision import resize_rgb_bilinear


MODEL_DIR = Path.home() / '.cache' / 'shizhen' / 'models'
MODEL_PATH = MODEL_DIR / 'dinov2-small-q8.onnx'
MODEL_URL = ('https://huggingface.co/Xenova/dinov2-small/resolve/'
             'c2bb04a51fab207c420665f1946016107bffc701/onnx/model_quantized.onnx')
MODEL_SHA256 = '3afdc8bc63b50558d6e5770f5b799bb82455c2311183a2de43803f343a29d917'
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)
MODEL_NAME = 'DINOv2-small · 全图与局部取景'


def install_model():
    """Explicit deployment step. Selection itself never accesses the network."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=MODEL_DIR, suffix='.partial', delete=False) as output:
        draft = Path(output.name)
    try:
        digest = hashlib.sha256()
        with urlopen(MODEL_URL, timeout=90) as source, draft.open('wb') as out:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise ValueError('选片模型下载校验失败')
        os.replace(draft, MODEL_PATH)
    finally:
        draft.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _session(path, mtime_ns):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


def _views(rgb):
    h, w = rgb.shape[:2]
    if w >= h:
        sides = [rgb[:, :round(.55 * w)], rgb[:, round(.45 * w):]]
    else:
        sides = [rgb[:round(.55 * h)], rgb[round(.45 * h):]]
    center = rgb[h // 8:h - h // 8, w // 5:w - w // 5]
    return [rgb, *sides, center]


def encode_finalists(samples, previews):
    """Return unit-length vectors for the whole picture and three large regions."""
    if not previews or not MODEL_PATH.is_file():
        return None
    try:
        session = _session(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
        output_name = session.get_outputs()[0].name
        input_name = session.get_inputs()[0].name
        encoded = []
        for sample in samples:
            with av.open(str(Path(previews) / f'{sample.t}.jpg')) as image:
                rgb = next(image.decode(video=0)).to_ndarray(format='rgb24')
            views = []
            for crop in _views(rgb):
                image = resize_rgb_bilinear(crop, 224, 224).astype(np.float32) / 255
                tensor = np.ascontiguousarray(((image - MEAN) / STD).transpose(2, 0, 1)[None])
                # Per-view inference keeps dynamic quantization independent of other photos.
                token = session.run([output_name], {input_name: tensor})[0][0, 0]
                views.append(token / max(1e-8, np.linalg.norm(token)))
            encoded.append(views)
        return np.asarray(encoded, dtype=np.float32)
    except (OSError, ValueError, StopIteration, RuntimeError, ort.capi.onnxruntime_pybind11_state.Fail) as exc:
        logging.warning('组照局部内容比较不可用，沿用全图比较：%s', exc)
        return None


def distinct_expression(first, second):
    """Only compare signatures from a continuous track in the same source window."""
    if not first or not second or first.get('window_index') is None or first.get('track_no') is None:
        return False
    if (first['window_index'], first['track_no']) != (second.get('window_index'), second.get('track_no')):
        return False
    a, b = first.get('expression_signature'), second.get('expression_signature')
    if not a or not b or len(a) != len(b):
        return False
    return np.linalg.norm(np.subtract(a, b)) > .28


def repeated_content(views, index):
    """Score evidence of the same subject after reframing, including split screens."""
    full = views[:, 0] @ views[index, 0]
    best = (views @ views[index].T).max(axis=(1, 2))
    # A crop must match confidently AND improve on the full picture to supply
    # evidence of reframing. Related colors alone cannot veto another subject.
    global_repeat = np.clip((full - .78) / .16, 0, 1)
    local_match = np.clip((best - .74) / .15, 0, 1)
    reframing = np.clip((best - full - .045) / .12, 0, 1)
    return np.maximum(global_repeat, local_match * reframing)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='安装拾帧本地组照模型')
    parser.add_argument('--install-model', required=True, action='store_true')
    parser.parse_args()
    install_model()
    print(MODEL_PATH)
