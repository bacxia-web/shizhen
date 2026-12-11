"""Review a contact sheet with an installed, loopback-only Ollama vision model."""
from __future__ import annotations

import base64
from contextlib import contextmanager, nullcontext
import http.client
import io
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
from urllib.parse import urlsplit

import av
import numpy as np

MODEL = "qwen3.5:9b"
# Readable label font without a system font or Pillow dependency.
DIGITS = (
    "01110 10001 10011 10101 11001 10001 01110", "00100 01100 00100 00100 00100 00100 01110",
    "01110 10001 00001 00010 00100 01000 11111", "11110 00001 00001 01110 00001 00001 11110",
    "00010 00110 01010 10010 11111 00010 00010", "11111 10000 10000 11110 00001 00001 11110",
    "00110 01000 10000 11110 10001 10001 01110", "11111 00001 00010 00100 01000 01000 01000",
    "01110 10001 10001 01110 10001 10001 01110", "01110 10001 10001 01111 00001 00010 01100",
)


def _sheet(frames, action_comparison=False):
    aspect = np.median([f.shape[1] / f.shape[0] for f in frames])
    width, height = (480, 276) if aspect > 1.35 else (284, 404) if aspect < .8 else (364, 350)
    cols = min(len(frames), 3)
    if action_comparison:
        width, height = int(width * 1.4), int(height * 1.4)
    bar = 32
    canvas = np.full((((len(frames) + cols - 1) // cols) * (height + bar), cols * width, 3), 38, np.uint8)
    for i, rgb in enumerate(frames):
        x, y = i % cols * width, i // cols * (height + bar)
        canvas[y:y + bar, x:x + width] = 244
        for j, digit in enumerate(f"{i + 1:02d}"):
            pixels = [[int(c) for c in row] for row in DIGITS[int(digit)].split()]
            mask = np.kron(pixels, np.ones((3, 3), np.uint8)).astype(bool)
            left = x + 9 + j * 20
            canvas[y + 5:y + 26, left:left + 15][mask] = 10
        h, w = rgb.shape[:2]
        scale = min((width - 4) / w, (height - 4) / h, 1.)
        rw, rh = max(1, int(w * scale)), max(1, int(h * scale))
        thumb = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24").reformat(
            width=rw, height=rh, format="rgb24").to_ndarray()
        left, top = x + (width - rw) // 2, y + bar + (height - rh) // 2
        canvas[top:top + rh, left:left + rw] = thumb
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mjpeg") as output:
        stream = output.add_stream("mjpeg", rate=1)
        stream.width, stream.height = canvas.shape[1], canvas.shape[0]
        stream.pix_fmt = "yuvj420p"
        frame = av.VideoFrame.from_ndarray(canvas, format="rgb24")
        for packet in (*stream.encode(frame), *stream.encode()):
            output.mux(packet)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _api(address, route, payload, timeout):
    conn = http.client.HTTPConnection(*address, timeout=timeout)
    try:
        conn.request("POST", "/api/" + route, body=json.dumps(payload).encode(),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read(1_000_000))
        if response.status != 200 or "error" in data:
            raise RuntimeError(f"本机 Ollama 请求失败（{response.status}）")
        return data
    finally:
        conn.close()


def _ready(address):
    try:
        info = _api(address, "show", {"model": MODEL}, 2)
        return "vision" in info.get("capabilities", []) and not (info.get("remote_model") or info.get("remote_host"))
    except (OSError, ValueError, RuntimeError, http.client.HTTPException):
        return False


@contextmanager
def _local_ollama():
    host = os.getenv("OLLAMA_HOST", "").strip()
    configured = urlsplit(host if "://" in host else "//" + host)
    if configured.hostname in {"localhost", "127.0.0.1", "::1"}:
        address = ("127.0.0.1" if configured.hostname == "localhost" else configured.hostname,
                   configured.port or 11434)
        if _ready(address):
            yield address
            return
    default = ("127.0.0.1", 11434)
    if _ready(default):
        yield default
        return

    binary = shutil.which("ollama")
    models = Path(os.getenv("OLLAMA_MODELS") or (Path.home() / ".ollama/models")).expanduser()
    if not binary or not (models / "manifests/registry.ollama.ai/library/qwen3.5/9b").is_file():
        raise RuntimeError("本机未找到已安装的 Ollama 与 Qwen3.5 9B 视觉模型")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = sock.getsockname()
    env = {k: v for k, v in os.environ.items() if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
    env.update(OLLAMA_HOST=f"{address[0]}:{address[1]}", OLLAMA_NO_CLOUD="1", OLLAMA_NOPRUNE="1",
               OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NUM_PARALLEL="1", OLLAMA_CONTEXT_LENGTH="4096")
    proc = subprocess.Popen([binary, "serve"], env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline and proc.poll() is None:
            if _ready(address):
                yield address
                return
            time.sleep(.15)
        raise RuntimeError("本机视觉服务启动失败，或已安装的模型缺少视觉能力")
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            proc.wait()


def review_contact_sheet(candidates: list[dict], context: str, progress, *, target_count: int = 6,
                         action_comparison=False, incumbent=None, measured_winner=None, get_model=None) -> dict:
    """Preserve the ordered slot-to-PTS mapping, including unsuccessful replies."""
    count = min(len(candidates), 12)
    pick_count = min(target_count, count)
    order = list(range(len(candidates)))
    if len(order) > count:
        order = sorted(order, key=lambda i: candidates[i]['score'], reverse=True)[:count]
    slots = [dict(slot=pos, action_id=candidates[i].get('action_id', ''),
                  pts_us=candidates[i].get('pts_us'), time=candidates[i]['time'],
                  hint=candidates[i].get('hint', '')) for pos, i in enumerate(order, 1)]
    audit = dict(mode='deep', planned=slots, sent=[], returned=[], returned_pts_us=[], raw='',
                 indices=order[:pick_count], fallback=False, model=MODEL, input='等尺寸编号候选拼图')
    if count <= 1:
        audit['summary'] = '候选少于两张，直接沿用原尺寸复核结果。'
        return audit

    prompt = f'你是日常相册的图片编辑。每张单看都值得留，几张放在一起又各有内容。只凭实际图像和附近上下文判断，图片白条编号从 01 到 {count:02d}。'
    if action_comparison:
        prompt += ('这是同一片段依时间排列的连拍。先判断主要拍的是谁或什么，再选单张最能表现它的一格。'
                   '人物互动看动作是否发生；物品、动物、风景、动画看主体是否清楚完整，有无遮挡。'
                   '附带小窗或角落的脸不代表主体。静态取景也可胜出。仅当表情对主要内容有意义时比较表情。'
                   '对白只帮助定位，实际可见的画面是依据。')
        old_slot = next((s['slot'] for s in slots if s['pts_us'] == incumbent), None)
        if old_slot:
            prompt += f'上一轮代表是 {old_slot:02d}。只有其他帧有明确可见的优势才替换，近似平手请保留 {old_slot:02d}。'
        measured_slot = next((s['slot'] for s in slots if s['pts_us'] == measured_winner), None)
        if measured_slot and measured_slot != old_slot:
            prompt += f'几何姿态与细节初评推荐 {measured_slot:02d}，请重点核对它与上一张的动作差别，自行决定。'
    else:
        prompt += ('每格是一张候选照片。先选单独值得保留的最佳一张，再选确有新增内容的照片。'
                   '没有可留的可以返回空数组。注重画面主体、情节和拍摄质量。人物、物品、风景、动画均可。'
                   '相同内容不凑数，角落小窗里是否有人脸不影响主画面的取舍。')
    timeline = [f"{s['slot']:02d}={s['time']:.3f}秒" + ('' if action_comparison else ' ' + s['hint'][:40])
                for s in slots]
    prompt += '\n各格在原片的位置：' + '，'.join(timeline)
    prompt += '\n相关上下文：' + str(context)[:1000]
    amount = '恰好 1' if action_comparison else f'0 至 {pick_count}'
    prompt += (f'\n返回 JSON 对象，ids 是 {amount} 个不同格号构成的整数数组，'
               'reason 是一句简短中文，说明所选最佳格实际可见的优势。')
    if action_comparison:
        prompt += '另给布尔字段 improved，只有胜出画面相较上一张出现明确动作或画质改善才填 true。'
    progress(0, '正在准备本地视觉复核')
    try:
        manager = nullcontext(get_model()) if get_model else _local_ollama()
        with manager as address:
            picture = _sheet([candidates[i]['rgb'] for i in order], action_comparison)
            progress(15, f'本机 Qwen 正在比较 {count} 张' + ('同动作照片' if action_comparison else '动作代表'))
            audit['sent'] = slots
            result = _api(address, 'chat', {'model': MODEL, 'messages': [
                {'role': 'user', 'content': prompt, 'images': [picture]}],
                'stream': False, 'think': False, 'format': 'json',
                'options': {'num_ctx': 4096, 'temperature': 0, 'num_predict': 256}}, 120)
        content = result['message']['content'].strip()
        audit['raw'] = content[:2400]
        start, end = content.find('{'), content.rfind('}')
        if start < 0 or end < start:
            raise ValueError('视觉模型没有返回 JSON 编号')
        reply = json.loads(content[start:end + 1])
        ids = reply['ids']
        audit['returned'] = ids
        if (not isinstance(ids, list) or len(ids) > pick_count or (action_comparison and len(ids) != 1)
                or not all(type(i) is int and 1 <= i <= count for i in ids) or len(set(ids)) != len(ids)):
            raise ValueError('视觉模型返回的编号不完整、越界或重复')
        audit.update(indices=[order[i - 1] for i in ids],
                     returned_pts_us=[slots[i - 1]['pts_us'] for i in ids],
                     improved=reply.get('improved') is True,
                     reason=str(reply.get('reason') or '')[:300],
                     summary=f'本机视觉模型已从 {count} 张照片中选出 {len(ids)} 张。')
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, http.client.HTTPException) as exc:
        message = str(exc).strip().splitlines()[0][:180] if str(exc).strip() else type(exc).__name__
        audit.update(mode='fallback', fallback=True, summary=f'采用本轮画面评分，视觉复核失败：{message}')
    progress(100, '本地视觉复核结束')
    return audit
