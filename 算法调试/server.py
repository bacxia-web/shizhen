"""Local-only HTTP interface for the portrait picker."""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import importlib
import io
import json
import logging
import math
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from functools import cache as cached
from urllib.request import urlopen

from flask import Flask, abort, jsonify, request, send_file
from werkzeug.exceptions import HTTPException
from werkzeug.serving import make_server

import audio_context
import cloud_review
import picker
import stage_archive
import video_io
import vision
from video_io import probe_video

HERE = Path(__file__).resolve().parent
SAMPLES_DIR = Path(os.environ.get('SHIZHEN_SAMPLES_DIR') or (HERE.parent / '测试素材')).expanduser().resolve()
RESULTS_DIR = Path(os.environ.get('SHIZHEN_RESULTS_DIR') or (HERE.parent / '测试结果' / '网页选片')).expanduser().resolve()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
if os.environ.get('SHIZHEN_CACHE_DIR'):
    CACHE_DIR = Path(os.environ['SHIZHEN_CACHE_DIR']).expanduser().resolve()
elif sys.platform == 'darwin':
    CACHE_DIR = Path.home() / 'Library' / 'Caches' / '拾帧选片'
else:
    CACHE_DIR = Path(os.environ.get('XDG_CACHE_HOME') or (Path.home() / '.cache')).expanduser().resolve() / 'shizhen-picker'
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_CORS_ORIGINS = ('https://mossbell.cn', 'https://www.mossbell.cn', 'https://bacxia-web.github.io')
STATIC_ROOT_FILES = frozenset({'app.css', 'app.js', 'archive.js', 'runtime-config.js'})
SESSION = tempfile.TemporaryDirectory(prefix='拾帧-')
TEMP = Path(SESSION.name)
PARAM_LIMITS = dict(coarse_step=(4, 16), dense_step=(.25, 1), fine_step=(.05, .25),
                    expression_weight=(0, 1), diversity=(0, 1), audio_weight=(0, 1))
COVERS = {
    'OmUgytgprps': ('街角微笑', 9.0),
    'D84ZBPuGbx4': ('霓虹夜景', 12.3),
    '0KxSzThG4HI': ('伦敦情侣', 29.5),
    '5pYrqWFvY0o': ('海边落日', 54.0),
    '865wre3mB5E': ('林间回眸', 38.2),
    'ac32614813': ('竖屏写真', 21.0),
}


def read_catalog():
    catalog = {}
    manifest = SAMPLES_DIR / 'manifest.csv'
    if not manifest.exists():
        return catalog
    with manifest.open(encoding='utf-8-sig') as fp:
        for row in csv.DictReader(fp):
            path = (SAMPLES_DIR / row['relative_path']).resolve()
            if not path.is_relative_to(SAMPLES_DIR) or not path.is_file():
                continue
            key = row['id']
            duration = float(row['duration_sec'])
            name, cover = COVERS.get(key, (path.stem.removeprefix(key + '_').replace('_', ' '),
                                          duration * .39))
            catalog[key] = dict(meta=dict(id=key, name=name, width=int(row['width']),
                                          height=int(row['height']), duration=duration,
                                          category=row['category'].partition('_')[2],
                                          preview_time=cover, video=f'/api/samples/{key}/video',
                                          preview=f'/api/samples/{key}/preview.jpg'),
                                path=path, cover=cover)
    return {key: catalog[key] for key in dict.fromkeys([*COVERS, *catalog]) if key in catalog}


def parse_trusted_hosts():
    hosts = ['localhost', '127.0.0.1']
    extra = os.environ.get('SHIZHEN_TRUSTED_HOSTS', '')
    for raw in extra.split(','):
        host = raw.strip()
        if host and host not in hosts:
            hosts.append(host)
    return hosts


catalog = read_catalog()
app = Flask(__name__, static_folder=str(HERE / 'static'), static_url_path='/static')
app.config['TRUSTED_HOSTS'] = parse_trusted_hosts()
app.json.ensure_ascii = False
lock = threading.RLock()
session_cloud_key = ''
cloud_test_lock = threading.Lock()
preview_workers = threading.Semaphore(2)
scrub_workers = threading.Semaphore(2)
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='portrait-picker')
sources = OrderedDict()
jobs = {}
# Only the worker reads feature caches, so weights can change without racing inference.
feature_caches = OrderedDict()
# Pick up algorithm edits between runs while keeping the current video's upload.
algorithm_modules = (video_io, vision, audio_context, picker)


@cached
def asset_digest(path, size, modified):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_stamps():
    paths = [Path(module.__file__) for module in algorithm_modules]
    paths.extend(HERE.glob('*.swift'))
    paths.extend(HERE.glob('expression_*.py'))
    paths.extend([HERE / 'local_review.py', HERE / 'cloud_review.py', HERE / 'album_content.py', HERE / 'stage_archive.py'])
    paths.extend((HERE / 'models').glob('*.task'))
    return {path.name: asset_digest(path, path.stat().st_size, path.stat().st_mtime_ns)
            for path in paths if path.is_file()}


last_code = code_stamps()


def refresh_algorithm():
    global last_code
    current = code_stamps()
    if current != last_code:
        import sys
        for name in ('local_review', 'cloud_review', 'expression_scan', 'expression_choice', 'expression_review', 'album_content'):
            if name in sys.modules:
                importlib.reload(sys.modules[name])
        for module in algorithm_modules:
            importlib.reload(module)
        feature_caches.clear()
        last_code = current


def token():
    return uuid.uuid4().hex


def write_json(path, data):
    draft = path.with_name(f'.{path.name}-{token()}.part')
    try:
        with draft.open('x', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


def read_json(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def fail(message, code=400):
    return jsonify(error=message), code


def allowed_origins():
    raw = os.environ.get('SHIZHEN_CORS_ORIGINS')
    if raw is None:
        return set(DEFAULT_CORS_ORIGINS)
    return {item.strip().rstrip('/') for item in raw.split(',') if item.strip()}


def is_origin_allowed(origin):
    if not origin:
        return True
    cleaned = origin.rstrip('/')
    return cleaned == request.host_url.rstrip('/') or cleaned in allowed_origins()


def configured_access_token():
    return os.environ.get('SHIZHEN_ACCESS_TOKEN', '').strip()


def provided_access_token():
    auth = request.headers.get('Authorization', '').strip()
    if auth.lower().startswith('bearer '):
        return auth[7:].strip()
    header_token = request.headers.get('X-Shizhen-Token', '').strip()
    if header_token:
        return header_token
    return request.args.get('token', '').strip()


def is_authenticated():
    expected = configured_access_token()
    if not expected:
        return True
    supplied = provided_access_token()
    return bool(supplied) and hmac.compare_digest(supplied, expected)


@app.before_request
def guard_origin_and_auth():
    origin = request.headers.get('Origin')
    if request.method == 'OPTIONS' and request.path.startswith('/api/'):
        if origin and not is_origin_allowed(origin):
            abort(403)
        return app.make_response(('', 204))
    if request.method in ('POST', 'DELETE'):
        if origin:
            if not is_origin_allowed(origin):
                abort(403)
        elif request.headers.get('Sec-Fetch-Site') == 'cross-site':
            abort(403)
    if request.path.startswith('/api/') and request.path != '/api/health':
        if not is_authenticated():
            response = jsonify(error='需要有效的访问口令。', auth_required=True)
            response.status_code = 401
            response.cache_control.no_store = True
            return response


@app.after_request
def apply_cors_headers(response):
    origin = request.headers.get('Origin')
    if origin and is_origin_allowed(origin):
        response.headers['Access-Control-Allow-Origin'] = origin.rstrip('/')
        response.headers.add('Vary', 'Origin')
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, DELETE, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization, X-Shizhen-Token'
        response.headers['Access-Control-Expose-Headers'] = 'X-Frame-Time, X-Video-Duration, Content-Disposition'
        response.headers['Access-Control-Max-Age'] = '600'
    return response


@app.errorhandler(HTTPException)
def http_error(exc):
    return fail('请求的内容不存在。' if exc.code == 404 else exc.description, exc.code)


@app.get('/')
def home():
    return app.send_static_file('index.html')


@app.get('/<filename>')
def root_static(filename):
    if filename not in STATIC_ROOT_FILES:
        abort(404)
    if filename == 'runtime-config.js':
        response = app.response_class(
            "'use strict';\nwindow.SHIZHEN_CONFIG = { apiBase: '', sameOrigin: true };\n",
            mimetype='application/javascript; charset=utf-8',
        )
        response.cache_control.no_store = True
        return response
    return app.send_static_file(filename)


@app.get('/api/health')
def health():
    required = bool(configured_access_token())
    response = jsonify(app='shizhen-local-picker', ready=True, selection_policy=picker.POLICY,
                       cloud_review_model=cloud_review.MODEL, auth_required=required,
                       authenticated=is_authenticated())
    response.cache_control.no_store = True
    return response


def current_cloud_key():
    with lock:
        if session_cloud_key:
            return session_cloud_key, 'session'
        key = os.environ.get('DASHSCOPE_API_KEY', '').strip()
        return (key, 'environment') if key else ('', 'none')


@app.route('/api/cloud-review/config', methods=['GET', 'POST', 'DELETE'])
def cloud_config():
    global session_cloud_key
    if request.method == 'POST':
        data = request.get_json(silent=True)
        key = data.get('api_key') if isinstance(data, dict) else None
        if not isinstance(key, str) or not re.fullmatch(r'[!-~]{8,512}', key.strip()):
            return fail('请粘贴完整的百炼北京 API Key。')
        with lock:
            session_cloud_key = key.strip()
    elif request.method == 'DELETE':
        with lock:
            session_cloud_key = ''
    key, source = current_cloud_key()
    response = jsonify(configured=bool(key), source=source, model=cloud_review.MODEL, region='北京')
    response.cache_control.no_store = True
    return response


@app.post('/api/cloud-review/test')
def cloud_connection_test():
    if not isinstance(request.get_json(silent=True), dict):
        return fail('请在拾帧的云端复核设置中发起连接测试。')
    key, _ = current_cloud_key()
    if not key:
        return fail('请先填写并保存百炼北京 API Key。')
    if not cloud_test_lock.acquire(blocking=False):
        return fail('连接测试正在进行，请稍候。', 409)
    try:
        return jsonify(cloud_review.test_connection(key))
    except cloud_review.CloudReviewError as exc:
        return fail(str(exc), 502)
    finally:
        cloud_test_lock.release()


@app.get('/api/samples')
def samples():
    return jsonify(samples=[item['meta'] for item in catalog.values()])


@app.get('/api/samples/<key>/preview.jpg')
def preview(key):
    item = catalog.get(key)
    if not item:
        abort(404)
    directory = CACHE_DIR / '素材封面'
    directory.mkdir(parents=True, exist_ok=True)
    path = item['path']
    target = directory / f'{key}-{path.stat().st_mtime_ns}-{item["cover"]:.2f}.jpg'
    with preview_workers:
        if not target.exists():
            tmp = directory / f'{token()}.jpg'
            try:
                subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(item['cover']),
                                '-i', str(path), '-frames:v', '1', '-vf',
                                'scale=800:800:force_original_aspect_ratio=decrease:force_divisible_by=2',
                                '-q:v', '3', '-y', str(tmp)], check=True, capture_output=True, timeout=45)
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
    return send_file(target, max_age=86400)


@app.get('/api/samples/<key>/video')
def sample_video(key):
    item = catalog.get(key)
    if not item:
        abort(404)
    return send_file(item['path'], conditional=True)


@lru_cache(maxsize=24)
def frame_meta(path, mtime_ns):
    return video_io.probe_video(path)


@app.get('/api/samples/<key>/frame', defaults={'sample': True})
@app.get('/api/sources/<key>/frame', defaults={'sample': False})
def timeline_frame(key, sample):
    item = catalog.get(key) if sample else get_source(key)
    if not item:
        abort(404)
    try:
        seconds = float(request.args.get('t', 0))
        step = int(request.args.get('step', 0))
        if not math.isfinite(seconds) or step not in (-1, 0, 1):
            raise ValueError()
    except (TypeError, ValueError):
        return fail('请使用有效的时间点和逐帧方向。')
    download = request.args.get('download') == '1'
    path = item['path']
    try:
        with scrub_workers:
            meta = frame_meta(path, path.stat().st_mtime_ns)
            t = round(max(0, min(seconds, meta.duration_us / 1e6)) * 1e6)
            actual, pixels = video_io.read_neighbor(meta, t, step, None if download else 1280)
            data = video_io.jpeg_bytes(pixels, qscale=2 if download else 4)
    except Exception:
        logging.exception('无法定位原片画面')
        return fail('当前画面无法解码。请选择其他时间点。', 422)
    result = send_file(io.BytesIO(data), mimetype='image/jpeg', as_attachment=download,
                       download_name=f'拾帧-{actual / 1e6:.3f}s.jpg')
    result.headers['X-Frame-Time'] = f'{actual / 1e6:.6f}'
    result.headers['X-Video-Duration'] = f'{meta.duration_us / 1e6:.6f}'
    return result


def get_source(key):
    with lock:
        cached = sources.get(key)
    if cached:
        return cached if cached['path'].is_file() else None
    if key.startswith('sample-'):
        sample = catalog.get(key[7:])
        if sample and sample['path'].is_file():
            public = {k: sample['meta'][k] for k in ('name', 'width', 'height', 'duration')}
            return dict(public=dict(public, id=key), path=sample['path'])
    elif re.fullmatch(r'upload-[0-9a-f]{64}', key):
        root = RESULTS_DIR / '.原片'
        try:
            public = read_json(root / (key + '.json'))
            path = root / key
            if path.is_file():
                return dict(public=public, path=path)
        except (OSError, ValueError):
            pass
    return None


def playable(public):
    key = public['id']
    available = get_source(key) is not None
    base = f'/api/sources/{key}'
    return dict(public, available=available, video=base + '/video' if available else None,
                frame=base + '/frame' if available else None)


@app.get('/api/sources/<key>/video')
def source_video(key):
    item = get_source(key)
    if not item:
        abort(404)
    name = item['public']['name']
    mime = mimetypes.guess_type(item['path'].name)[0] or mimetypes.guess_type(name)[0]
    return send_file(item['path'], conditional=True, download_name=name, mimetype=mime)


def remember(key, public, path):
    with lock:
        sources[key] = dict(public=public, path=path)
        sources.move_to_end(key)
        if len(sources) > 16:
            sources.popitem(last=False)
    return playable(public)


@app.post('/api/sources')
def new_source():
    if request.is_json:
        data = request.get_json(silent=True)
        sid = data.get('sample_id') if isinstance(data, dict) else None
        item = catalog.get(sid) if isinstance(sid, str) else None
        if not item:
            return fail('找不到这段样片。', 404)
        try:
            source = get_source('sample-' + sid)
            return jsonify(remember('sample-' + sid, source['public'], source['path']))
        except Exception:
            return fail('无法读取样片，请重新选择。', 422)

    if request.mimetype == 'application/octet-stream':
        filename = request.args.get('filename', '')
        stream = request.stream
    else:
        video = request.files.get('video')
        filename = video.filename if video else ''
        stream = video.stream if video else None
    if not filename or stream is None:
        return fail('请选择一个本地视频文件。')
    name = Path(filename.replace('\\', '/')).name
    root = RESULTS_DIR / '.原片'
    draft = root / (token() + '.part')
    try:
        root.mkdir(exist_ok=True, parents=True)
        # Include the display name in the identity so two differently named
        # imports keep their own history label. Repeated uploads reuse storage.
        digest = hashlib.sha256(name.encode('utf-8') + b'\0')
        with draft.open('xb') as destination:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
                destination.write(chunk)
        key = 'upload-' + digest.hexdigest()
        existing = get_source(key)
        if existing:
            return jsonify(playable(existing['public']))
        meta = probe_video(draft)
        public = dict(id=key, name=name, width=meta.width, height=meta.height,
                      duration=round(meta.duration_us / 1_000_000, 3))
        path = root / key
        draft.replace(path)
        write_json(root / (key + '.json'), public)
        return jsonify(remember(key, public, path))
    except OSError as exc:
        if exc.errno == 28:
            return fail('本机空间不足，请释放空间后重试。', 507)
        return fail('无法保存或解码该视频，请检查文件。', 422)
    except Exception:
        return fail('无法解码该视频，请确认文件包含可读取的视频画面。', 422)
    finally:
        draft.unlink(missing_ok=True)


def parse_params(raw):
    switches = {'deep_review', 'cloud_review'}
    if not isinstance(raw, dict) or raw.keys() - (PARAM_LIMITS.keys() | switches):
        raise ValueError('选片参数无法识别。')
    params = {**picker.DEFAULTS, 'deep_review': False, 'cloud_review': False}
    for key, value in raw.items():
        if key in switches:
            if not isinstance(value, bool):
                raise ValueError('大模型复核需设置为开或关。')
            params[key] = value
            continue
        lo, hi = PARAM_LIMITS[key]
        if (isinstance(value, bool) or not isinstance(value, (float, int))
                or not math.isfinite(value) or not lo <= value <= hi):
            raise ValueError(f'参数 {key} 需在 {lo} 到 {hi} 之间。')
        params[key] = value
    return params


def public_result(jid, record):
    frames = []
    for item in record['frames']:
        endpoint = f'/api/jobs/{jid}/frames/{item["rank"]}'
        frame = {k: v for k, v in item.items() if k not in ('file', 'thumb')}
        frames.append(dict(frame, url=endpoint + '/photo', thumbnail=endpoint + '/thumb',
                           download=endpoint + '/download'))
    return dict(selection_policy=record.get('selection_policy', '历史人像版'), frames=frames, stats=record['stats'], note=record.get('note', ''),
                segments=record.get('segments', []), review=record.get('review', {}),
                actions=record.get('actions', []), elapsed=record['elapsed'],
                audio=record['audio'], params=record['params'], zip=f'/api/jobs/{jid}/photos.zip')


SUMMARY_FIELDS = ('id', 'state', 'percent', 'stage', 'source', 'params', 'created_at',
                  'started_at', 'finished_at', 'elapsed', 'first_batch_seconds', 'legacy',
                  'stages', 'error', 'selection_policy')


def summary(job):
    return {k: job[k] for k in SUMMARY_FIELDS if k in job}


def save_status(job):
    write_json(job['folder'] / '运行状态.json', summary(job))


def now_iso():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def read_summary(folder):
    state = folder / '运行状态.json'
    record_path = folder / '选片记录.json'
    if state.exists():
        item = read_json(state)
        if item['state'] in ('queued', 'running'):
            if record_path.exists():
                record = read_json(record_path)
                item.update(state='done', percent=100, stage='选片完成',
                            stages=record['stages'], elapsed=record['elapsed'],
                            first_batch_seconds=record['first_batch_seconds'],
                            finished_at=record['finished_at'])
            else:
                item.update(state='error', stage='运行中断', stages=stage_archive.counts(folder),
                            error='服务已停止。本轮已保存的阶段照片和动作取舍仍可查看。')
        return item
    record = read_json(record_path)
    try:
        created = datetime.strptime(folder.name[:15], '%Y%m%d-%H%M%S').astimezone()
    except ValueError:
        created = datetime.fromtimestamp(record_path.stat().st_mtime).astimezone()
    return dict(id=record['job_id'], created_at=created.isoformat(), state='done',
                percent=100, stage='选片完成', legacy=True, stages={}, source=record['source'],
                params=record['params'], elapsed=record['elapsed'])


@lru_cache(maxsize=32)
def disk_job(jid):
    for folder in RESULTS_DIR.glob('*_' + jid[:6]):
        try:
            item = read_summary(folder)
            if item['id'] != jid:
                continue
            item['folder'] = folder
            if not item['legacy']:
                item['stages'] = stage_archive.counts(folder)
            if item['state'] == 'done':
                record = read_json(folder / '选片记录.json')
                item.update(files=record['frames'], result=public_result(jid, record),
                            actions=record.get('actions', []), elapsed=record['elapsed'])
            else:
                path = folder / '动作过程.json'
                item['actions'] = read_json(path) if path.exists() else []
            return item
        except (OSError, ValueError, KeyError):
            logging.exception('历史记录无法读取 %s', folder)
    return None


def find_job(jid):
    if not re.fullmatch('[0-9a-f]{32}', jid):
        return None
    with lock:
        active = jobs.get(jid)
    return active or disk_job(jid)


@app.get('/api/history')
@app.get('/api/jobs')
def history():
    with lock:
        items = {jid: summary(item) for jid, item in jobs.items()}
        folders = {item['folder'] for item in jobs.values()}
    for folder in RESULTS_DIR.glob('*'):
        if folder in folders or folder.name.startswith('.') or not folder.is_dir():
            continue
        try:
            item = read_summary(folder)
            items.setdefault(item['id'], item)
        except (OSError, KeyError, ValueError):
            continue
    runs = sorted(items.values(), key=lambda item: item['created_at'], reverse=True)
    for row in runs:
        row['source'] = playable(row['source'])
    return jsonify(runs=runs)


@app.get('/api/jobs/<jid>/stages/<stage>')
def stage_page(jid, stage):
    item = find_job(jid)
    if not item or stage not in stage_archive.STAGES:
        abort(404)
    try:
        offset = int(request.args.get('offset', 0))
        limit = int(request.args.get('limit', 36))
        if offset < 0 or not 1 <= limit <= 500:
            raise ValueError
    except ValueError:
        return fail('分页参数无效。')
    total, rows = stage_archive.read_page(item['folder'], stage, offset, limit)
    for row in rows:
        url = f'/api/jobs/{jid}/preview/{row["pts_us"]}.jpg'
        row.update(url=url, thumbnail=url)
    return jsonify(stage=stage, offset=offset, total=total, frames=rows)


@app.get('/api/jobs/<jid>/preview/<int:timestamp>.jpg')
def preview_frame(jid, timestamp):
    item = find_job(jid)
    if not item:
        abort(404)
    path = item['folder'] / stage_archive.PHOTOS / f'{timestamp}.jpg'
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype='image/jpeg', max_age=86400)


@app.get('/api/jobs/<jid>/cloud-images/<int:group_no>/<int:pts_us>/<kind>')
def cloud_image(jid, group_no, pts_us, kind):
    if not 1 <= group_no <= 4 or kind not in ('full', 'crop'):
        abort(404)
    item = find_job(jid)
    if not item:
        abort(404)
    path = item['folder'] / '云端复核' / str(group_no) / f'{pts_us}-{kind}.jpg'
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype='image/jpeg', max_age=86400)


def run_job(jid, source, params, cloud_key=None):
    started = time.monotonic()
    job = jobs[jid]
    folder = job['folder']
    committed_actions = folder / '动作过程.json'
    completed_parts = {'audio': 0., 'picture': 0.}

    def update(part, percent, stage):
        with lock:
            completed_parts[part] = max(completed_parts[part], min(100., float(percent)))
            job['percent'] = round(.21 * completed_parts['audio'] + .78 * completed_parts['picture'], 1)
            if part == 'picture' or not completed_parts['picture']:
                job['stage'] = stage

    def publish_frames(stage, rows):
        added = archive.append(stage, rows)
        with lock:
            job['stages'][stage] += added
            if added and job['first_batch_seconds'] is None:
                job['first_batch_seconds'] = round(time.monotonic() - started, 3)
                save_status(job)

    def publish_actions(actions):
        write_json(committed_actions, actions)
        # The picker may mutate its action dictionaries in later rounds.
        snapshot = read_json(committed_actions)
        with lock:
            job['actions'] = snapshot

    archive = None
    try:
        with lock:
            job.update(state='running', stage='正在读取视频', started_at=now_iso())
            save_status(job)
        refresh_algorithm()
        source_id = source['public']['id']
        cache = feature_caches.setdefault(source_id, {})
        feature_caches.move_to_end(source_id)
        while len(feature_caches) > 2:
            feature_caches.popitem(last=False)
        archive = stage_archive.StageArchive(folder)
        source_stat = source['path'].stat()
        audio_key = (source_stat.st_size, source_stat.st_mtime_ns, audio_context.model_signature())
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='portrait-audio') as audio_worker:
            audio_reused = 'audio' in cache and cache.get('audio_key') == audio_key
            if audio_reused:
                audio_input = cache['audio']
                update('audio', 100, '已载入声音线索')
            else:
                future = audio_worker.submit(audio_context.analyze_audio, source['path'],
                                             lambda p, s: update('audio', p, s))
                def audio_input():
                    cache['audio'] = future.result()
                    cache['audio_key'] = audio_key
                    return cache['audio']
            def compare_candidates(candidates, incumbent):
                return cloud_review.review_frames(cloud_key, candidates, incumbent)

            raw = picker.run_picker(
                source['path'], folder, params, lambda p, s: update('picture', p, s),
                audio_input, cache, on_stage_frames=publish_frames, on_actions=publish_actions,
                cloud_compare=compare_candidates if cloud_key else None)
        if any(job['stages'][k] != raw['stats'].get(k, 0) for k in stage_archive.STAGES):
            raise ValueError('阶段归档照片数与算法采样数不一致。')
        elapsed = round(time.monotonic() - started, 2)
        finished_at = now_iso()
        record = dict(job_id=jid, created_at=job['created_at'], started_at=job['started_at'],
                      finished_at=finished_at, first_batch_seconds=job['first_batch_seconds'],
                      source=source['public'], params=params, **raw, stage_index=stage_archive.INDEX,
                      stages=job['stages'], audio=cache['audio'], audio_reused=audio_reused,
                      algorithm_files=last_code, elapsed=elapsed)
        result = public_result(jid, record)
        write_json(folder / '选片记录.json', record)
        with lock:
            job.update(state='done', percent=100, stage='选片完成', files=raw['frames'],
                       actions=record.get('actions', []), result=result, elapsed=elapsed,
                       finished_at=finished_at)
            save_status(job)
    except Exception as exc:
        logging.exception('选片任务失败 %s', jid)
        with lock:
            job.update(state='error', stage='选片中断', finished_at=now_iso(),
                       elapsed=round(time.monotonic() - started, 2),
                       error=f'这轮分析中断，已归档的候选可继续查看。{str(exc)[:180]}')
            save_status(job)
    finally:
        if archive:
            archive.close()


@app.post('/api/jobs')
def start_job():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get('source_id'), str):
        return fail('请选择视频后再开始选片。')
    try:
        params = parse_params(data.get('params', {}))
    except ValueError as exc:
        return fail(str(exc))
    source = get_source(data['source_id'])
    if not source:
        return fail('原片不可用，请重新选择视频。', 404)
    cloud_key = None
    if params['cloud_review']:
        cloud_key, _ = current_cloud_key()
        if not cloud_key:
            return fail('请在云端复核设置中保存百炼北京 API Key，再开始本轮复核。')
    jid = token()
    title = Path(source['public']['name']).stem[:48] or '视频'
    folder = RESULTS_DIR / f'{datetime.now():%Y%m%d-%H%M%S}_{title}_{jid[:6]}'
    folder.mkdir(parents=True)
    job = dict(id=jid, selection_policy=picker.POLICY, state='queued', percent=0, stage='等待本机开始分析',
               folder=folder, params=params, source=source['public'], created_at=now_iso(),
               stages=dict.fromkeys(stage_archive.STAGES, 0), first_batch_seconds=None,
               actions=[], legacy=False)
    with lock:
        save_status(job)
        jobs[jid] = job
        worker.submit(run_job, jid, source, params, cloud_key)
    return jsonify(id=jid), 202


@app.get('/api/jobs/<jid>')
def job_state(jid):
    item = find_job(jid)
    if not item:
        abort(404)
    with lock:
        return jsonify(dict(summary(item), source=playable(item['source']),
                            actions=item.get('actions', []),
                            **({'result': item['result']} if 'result' in item else {})))


def completed(jid):
    item = find_job(jid)
    if not item or item['state'] != 'done':
        abort(404)
    return item


@app.get('/api/jobs/<jid>/frames/<int:rank>/<kind>')
def frame(jid, rank, kind):
    item = completed(jid)
    frames = item['files']
    if not 1 <= rank <= len(frames) or kind not in ('photo', 'thumb', 'download'):
        abort(404)
    file = frames[rank - 1]['thumb' if kind == 'thumb' else 'file']
    return send_file(item['folder'] / file, mimetype='image/jpeg',
                     as_attachment=kind == 'download', download_name=file, max_age=86400)


@app.get('/api/jobs/<jid>/photos.zip')
def download_zip(jid):
    item = completed(jid)
    if not item['files']:
        abort(404)
    archive = TEMP / f'{jid}.zip'
    if not archive.exists():
        draft = TEMP / f'{token()}.part'
        try:
            with zipfile.ZipFile(draft, 'w', compression=zipfile.ZIP_STORED) as result:
                for img in item['files']:
                    result.write(item['folder'] / img['file'], img['file'])
            os.replace(draft, archive)
        finally:
            draft.unlink(missing_ok=True)
    return send_file(archive, as_attachment=True, download_name='拾帧-精选照片.zip')


def open_chrome(url):
    subprocess.run(['open', '-g', '-a', 'Google Chrome', url], check=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='拾帧 · 日常选片')
    parser.add_argument('--host', default=os.environ.get('SHIZHEN_HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('SHIZHEN_PORT', '7866')))
    parser.add_argument('--open', action='store_true', help='就绪后在 Chrome 中打开')
    args = parser.parse_args()
    app.config['TRUSTED_HOSTS'] = parse_trusted_hosts()
    url = f'http://{args.host}:{args.port}'
    if args.open:
        try:
            with urlopen(url + '/api/health', timeout=1) as reply:
                existing = json.load(reply)
        except (OSError, ValueError):
            existing = {}
        if existing.get('app') == 'shizhen-local-picker' and existing.get('selection_policy') == picker.POLICY:
            open_chrome(url)
            raise SystemExit(0)
    server = make_server(args.host, args.port, app, threaded=True)
    print(f'拾帧已就绪　{url}', flush=True)
    if args.open:
        open_chrome(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        worker.shutdown(cancel_futures=True)
