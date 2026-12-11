"""Offline audio cues and timestamped speech transcript aligned to the first video PTS."""
from __future__ import annotations

import functools
import json
import os
import platform
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

RATE = 16000
HOP = RATE // 4
BLOCK = 90 * RATE
EPS = 1e-9

# General photography directives, emotional reactions, and everyday milestone/action cues.
# Positive delay looks slightly after a directive; negative delay looks slightly before a reaction.
CUES = (
    (r"笑一[个個下]|笑起来|笑起來|看[这這]里|看這裡|看[镜鏡][头頭]|回[个個]?[头頭]|转[个個]?[头頭]|轉[個个]?[頭头]|茄子|特[写寫]|拍一[张張下]|准[备備]|準[備备]|三二一|321|\b(?:smile|say cheese|look (?:here|at me)|turn around|ready|three two one)\b",
     "听到拍摄提示", .55),
    (r"吹[蜡蠟][烛燭]|许[个個]?[愿願]|許[個个]?[願愿]|[愿願]望|切蛋糕|干杯|乾杯|碰杯|生日快[乐樂]|抱一[抱下]|亲一[亲下]|親一[親下]|起跳|举杯|舉杯|恭喜|\b(?:blow|make a wish|happy birthday|cheers|congrats|jump)\b",
     "听到互动或仪式提示", .45),
    (r"好[漂好]亮|真漂亮|好看|太美了|好可[爱愛]|好棒|太棒了|好耶|厉害|厲害|\b(?:gorgeous|beautiful|perfect|great shot|awesome)\b",
     "听到赞美或叫好", -.25),
    (r"哈{2,}|哇[哦噢]?|耶{1,2}|\b(?:wow|ha(?:ha)+|yay)\b", "听到惊叹或笑语", -.12),
)
NEGATIVE_BEFORE = re.compile(
    r"(?:(?:[别別]|不要|不用|没有|沒有|[没沒不]|不是|談不上|谈不上|[壞坏])(?:再|想|太|那么|那麼|真|怎么|怎麼|一直|[说說]){0,2}|"
    r"\b(?:don't|dont|do not|no|not|never|can't|cannot|isn't|wasn't|isnt|wasnt)(?: (?:really|so|very|look|that)){0,3})\s*$",
    re.I,
)
NEGATIVE_AFTER = re.compile(r"^\s*(?:不[起出]|不[了好]|不上|不了|什么|什麼|个[啥屁]|個[啥屁])")


def _models():
    """Only select complete local snapshots. Explicit directories override auto-selection."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub")).expanduser()
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    repositories = []
    if apple:
        repositories.extend(("mlx-community/whisper-large-v3-turbo", "mlx-community/whisper-large-v3-mlx"))
    repositories.extend(("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "Systran/faster-whisper-large-v3",
                         "Systran/faster-whisper-medium", "Systran/faster-whisper-small",
                         "Systran/faster-whisper-base", "Systran/faster-whisper-tiny"))
    paths = []
    explicit = os.environ.get("SHIZHEN_WHISPER_MODEL")
    if explicit:
        paths.append((Path(explicit).expanduser(), "SHIZHEN_WHISPER_MODEL"))
    for repo in repositories:
        snapshots = hub / ("models--" + repo.replace("/", "--")) / "snapshots"
        paths.extend((p, repo) for p in sorted(snapshots.glob("*"), reverse=True))

    models, seen = [], set()
    for path, source in paths:
        path = path.resolve()
        if path in seen or not (path / "config.json").is_file():
            continue
        if apple and any((path / f).is_file() for f in ("weights.safetensors", "weights.npz")):
            engine = "mlx-whisper"
        elif all((path / f).is_file() for f in ("model.bin", "tokenizer.json")):
            engine = "faster-whisper"
        else:
            continue
        repo = path.parent.parent.name.removeprefix("models--").replace("--", "/")
        name = repo.split("/")[-1] if path.parent.name == "snapshots" else path.name
        models.append(dict(model=name, engine=engine, path=str(path), source=source))
        seen.add(path)
    return models


def model_signature():
    return tuple((m["engine"], m["path"]) for m in _models())


@functools.lru_cache(maxsize=1)
def _load_whisper(path):
    from faster_whisper import WhisperModel
    return WhisperModel(str(path), device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True)


def _sound_features(samples):
    # Four readings per second. Energy in eight frequency bands catches changes
    # in timbre that a pure volume envelope would miss.
    padded = np.pad(samples, (0, -len(samples) % HOP))
    windows = padded.reshape(-1, HOP)
    level = 10 * np.log10(np.maximum((windows ** 2).mean(axis=1), EPS))
    fft_windows = windows.reshape(-1, 8, 500)
    spectrum = np.abs(np.fft.rfft(fft_windows * np.hanning(500), axis=2)).mean(axis=1)
    bands = np.stack([spectrum[:, lo:hi].sum(axis=1) for lo, hi in
                      ((1, 4), (4, 9), (9, 16), (16, 32), (32, 55), (55, 90), (90, 145), (145, 251))], axis=1)
    bands /= np.maximum(bands.sum(axis=1, keepdims=True), EPS)
    return level, bands


def _acoustic_events(levels, bands, duration):
    if len(levels) < 4:
        return []
    baseline = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(levels, (8, 0), mode="edge"), 8)[:-1], axis=1)
    onset = np.clip((levels - baseline - 2) / 14, 0, 1)
    color = np.clip((np.abs(np.diff(bands, axis=0, prepend=bands[:1])).sum(axis=1) - .16) / .75, 0, 1)
    change = np.maximum(onset, .85 * color)
    times = np.arange(len(change)) * .25 + .125
    return [
        {"time": round(float(min(t, duration)), 3),
         "score": round(.4 + .35 * float(change[i]), 3),
         "kind": "acoustic",
         "uncertain": False,
         "reason": "声音突然增强" if onset[i] >= .85 * color[i] else "声音频谱发生变化"}
        for i, t in enumerate(times) if levels[i] > -52 and change[i] >= .35
        and change[i] == np.max(change[max(0, i - 2):i + 3])
    ]


def _word_cues(words, offset):
    text = "".join(w["word"].lower().replace("’", "'") for w in words)
    ends = np.cumsum([len(w["word"].lower().replace("’", "'")) for w in words])
    cues = []
    for pattern, reason, delay in CUES:
        for match in re.finditer(pattern, text):
            before = text[max(0, match.start() - 35):match.start()]
            after = text[match.end():match.end() + 8]
            if NEGATIVE_BEFORE.search(before) or NEGATIVE_AFTER.search(after):
                continue
            first = int(np.searchsorted(ends, match.start(), side="right"))
            last = int(np.searchsorted(ends, match.end(), side="left"))
            relevant = words[first:last + 1]
            if not relevant:
                continue
            confidence = float(np.mean([w["probability"] for w in relevant]))
            if confidence < .48:
                continue
            t = max(0, offset + relevant[-1]["end"] + delay)
            uncertain = confidence < .72
            label = f"{reason}「{match.group().strip()}」" + ("（听感存疑）" if uncertain else "")
            cues.append({
                "time": round(float(t), 3),
                "score": round(.78 + .19 * confidence, 3),
                "kind": "speech_cue",
                "uncertain": uncertain,
                "reason": label,
            })
    return cues


def _recognize(config, samples, offset):
    path = Path(config["path"])
    if not path.is_dir():
        raise FileNotFoundError(path)
    if config["engine"] == "mlx-whisper":
        import mlx_whisper
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        result = mlx_whisper.transcribe(samples, path_or_hf_repo=str(path), verbose=None,
                                        temperature=0., condition_on_previous_text=False, word_timestamps=True)
        segments, language = result["segments"], result["language"]
        # MLX returns the original timeline. A separate local voice detector
        # helps avoid promoting music or long silence as dialogue.
        speech = get_speech_timestamps(samples, VadOptions(threshold=.4, min_speech_duration_ms=150))
        intervals = [(s["start"] / RATE, s["end"] / RATE) for s in speech]
        language_probability = None
    else:
        model = _load_whisper(path)
        segs, info = model.transcribe(
            samples, vad_filter=True, vad_parameters={"threshold": .60, "min_speech_duration_ms": 250,
                                                      "min_silence_duration_ms": 450},
            beam_size=1, best_of=1, temperature=0, condition_on_previous_text=False, word_timestamps=True)
        segments, language = (asdict(s) for s in segs), info.language
        language_probability, intervals = info.language_probability, None

    cues, transcript = [], []
    length = len(samples) / RATE
    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue
        start = max(0., min(length, float(seg["start"])))
        end = max(start, min(length, float(seg["end"])))
        words = seg.get("words") or []
        probs = [float(w["probability"]) for w in words]
        mean_p = float(np.mean(probs)) if probs else .5
        min_p = min(probs, default=.5)
        supported = ((language_probability is None or language_probability >= .45)
                     and seg["avg_logprob"] >= -1.15 and seg["no_speech_prob"] <= .58
                     and seg["compression_ratio"] <= 2.25
                     and (intervals is None or any(left < end and right > start for left, right in intervals)))
        transcript.append(dict(start=round(offset + start, 3), end=round(offset + end, 3), text=text,
                               confidence=round(mean_p, 3), min_prob=round(min_p, 3), language=language,
                               usable=bool(supported), uncertain=bool(not supported or seg["avg_logprob"] < -.6
                                                                    or mean_p < .72 or min_p < .32),
                               words=[dict(text=w["word"], start=round(offset + min(length, max(0., float(w["start"]))), 3),
                                           end=round(offset + min(length, max(0., float(w["end"]))), 3),
                                           probability=round(float(w["probability"]), 3)) for w in words]))
        if supported:
            cues.extend(_word_cues(words, offset))
    return language, cues, transcript


def _speech_context_events(transcript, acoustic, duration):
    """Propose intervals from dense interactive speech or uncertain utterances paired with sound."""
    if not transcript:
        return []
    proposals = []
    acoustic_times = [e["time"] for e in acoustic]
    for i, item in enumerate(transcript):
        window_end = item["start"] + 6.5
        cluster = [u for u in transcript[i:] if u["start"] <= window_end]
        short_turns = sum(1 for u in cluster if (u["end"] - u["start"]) <= 2.4)
        uncertain_cnt = sum(1 for u in cluster if u["uncertain"])
        mid = min(duration, max(0.0, 0.5 * (cluster[0]["start"] + cluster[-1]["end"])))
        near_sound = any(abs(at - mid) <= 3.0 for at in acoustic_times)

        # Case 1: Rapid multi-turn interactive dialogue (directives/back-and-forth during an action)
        if len(cluster) >= 3 and short_turns >= 2:
            snippet = " / ".join(u["text"][:14] for u in cluster[:3])
            score = 0.76 + min(0.10, 0.025 * (len(cluster) - 2)) + (0.03 if near_sound else 0.0)
            note = "（含听不清字词，需结合画面补查）" if uncertain_cnt else ""
            proposals.append({
                "time": round(mid, 3),
                "score": round(min(0.89, score), 3),
                "kind": "speech_context",
                "uncertain": uncertain_cnt > 0,
                "reason": f"连续互动对白{note}：「{snippet}」",
            })
        # Case 2: Uncertain utterance coinciding with an acoustic event — preserve ambiguity and inspect visually
        elif item["uncertain"] and near_sound and len(item["text"]) >= 3:
            t = min(duration, max(0.0, 0.5 * (item["start"] + item["end"]) + 0.4))
            proposals.append({
                "time": round(t, 3),
                "score": 0.75,
                "kind": "speech_context",
                "uncertain": True,
                "reason": f"对白存疑但伴随声学变化（需画面补查）：「{item['text'][:18]}」",
            })
    return proposals


def _top_events(events, duration):
    # Preserve speech cues/context alongside acoustic spikes without letting music saturate the timeline.
    per_bin = {}
    selected = []
    priority_boost = {"speech_cue": 0.12, "speech_context": 0.06, "acoustic": 0.0}
    for item in sorted(events, key=lambda x: x["score"] + priority_boost.get(x.get("kind", "acoustic"), 0.0), reverse=True):
        t = max(0., min(item["time"], duration))
        bucket = int(t // 30)
        min_gap = 1.2 if item.get("kind") == "speech_cue" else 1.5
        if per_bin.get(bucket, 0) >= 8 or any(abs(t - e["time"]) < min_gap for e in selected):
            continue
        selected.append({**item, "time": round(t, 3)})
        per_bin[bucket] = per_bin.get(bucket, 0) + 1
        if len(selected) >= 240:
            break
    return sorted(selected, key=lambda e: e["time"])


def analyze_audio(path: Path, progress) -> dict:
    """Read all present audio, combine acoustic salience with local ASR transcript and cues.

    Only the first audio stream is used. Samples are consumed in bounded blocks.
    No network model lookup or media upload is performed.
    """
    path = Path(path).resolve()
    progress(0, "读取原片音轨")
    asr = dict(model=None, engine=None, path=None, source=None, language=None, languages=[],
               fallback=None, attempts=[], blocks=[], elapsed_seconds=0.)
    def finish(mode, summary, peaks=None, transcript=None, **extra):
        progress(100, "声音分析完成")
        return {"mode": mode, "summary": summary, "peaks": peaks or [],
                "transcript": transcript or [], "asr": asr, **extra}

    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time,duration:format=duration",
             "-of", "json", str(path)], capture_output=True, check=True, text=True,
        )
        meta = json.loads(probe.stdout)
        streams = meta.get("streams", [])
        if not any(s["codec_type"] == "audio" for s in streams):
            return finish("none", "原片没有音轨，按画面筛选。")
        video = next((s for s in streams if s["codec_type"] == "video"), {})
        start = float(video.get("start_time", 0))
        duration = float(video.get("duration") or meta.get("format", {}).get("duration") or 0)
    except (OSError, ValueError, subprocess.SubprocessError):
        return finish("unavailable", "音轨信息读取失败，按画面筛选。")

    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-copyts", "-i", str(path), "-map", "0:a:0",
           "-af", f"asetpts=PTS-({start:.6f})/TB,aresample={RATE}:async=1:first_pts=0",
           "-ac", "1", "-ar", str(RATE)]
    if duration > 0:
        cmd += ["-t", str(duration)]
    cmd += ["-f", "s16le", "pipe:1"]

    models = _models()
    model_index = 0
    if os.environ.get("SHIZHEN_WHISPER_MODEL") and not any(m["source"] == "SHIZHEN_WHISPER_MODEL" for m in models):
        asr["fallback"] = "指定目录没有可用的本机 Whisper 权重。"
    elif models and models[0]["source"] != "SHIZHEN_WHISPER_MODEL" and "large" not in models[0]["model"]:
        asr["fallback"] = "本机未发现完整的大模型权重，使用已安装模型。"
    speech_events, transcript, levels, bands = [], [], [], []
    consumed = 0
    try:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            while raw := proc.stdout.read(BLOCK * 2):
                samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
                level, spectrum = _sound_features(samples)
                levels.append(level)
                bands.append(spectrum)
                offset = consumed / RATE
                while model_index < len(models) and level.max() > -55:
                    model = models[model_index]
                    progress(min(96, int(96 * offset / max(duration, 1))), f"本机语音识别 · {model['model']}")
                    began = time.monotonic()
                    if len(asr["attempts"]) <= model_index:
                        asr["attempts"].append(dict(model, status="started"))
                    try:
                        language, cues, segs = _recognize(model, samples, offset)
                    except Exception as exc:
                        message = f"{type(exc).__name__}: {str(exc)[:220]}"
                        asr["attempts"][model_index].update(status="failed", error=message)
                        asr["fallback"] = f"{model['engine']} 加载或转写失败，{message}"
                        model_index += 1
                    else:
                        asr.update(model)
                        asr["attempts"][model_index]["status"] = "used"
                        if language not in asr["languages"]:
                            asr["languages"].append(language)
                        asr["language"] = "、".join(asr["languages"])
                        asr["blocks"].append(dict(start=round(offset, 3), end=round(offset + len(samples) / RATE, 3),
                                                  model=model["model"], engine=model["engine"], language=language,
                                                  elapsed_seconds=round(time.monotonic() - began, 3)))
                        speech_events.extend(cues)
                        transcript.extend(segs)
                        break
                    finally:
                        asr["elapsed_seconds"] = round(asr["elapsed_seconds"] + time.monotonic() - began, 3)
                consumed += len(samples)
                progress(min(98, int(98 * consumed / RATE / max(duration, 1))), "分析声音强弱与音色变化")
            if proc.wait() != 0:
                return finish("unavailable", "音轨解码失败，按画面筛选。")
    except OSError:
        return finish("unavailable", "音轨解码器不可用，按画面筛选。")

    if not levels or max(x.max() for x in levels) <= -55:
        return finish("silent", "音轨接近静音，按画面筛选。")
    length = consumed / RATE
    acoustic = _acoustic_events(np.concatenate(levels), np.concatenate(bands), length)
    usable = [item for item in transcript if item["usable"]]
    context_events = _speech_context_events(usable, acoustic, length)
    speech_count = len(transcript)
    peaks = _top_events(speech_events + context_events + acoustic, length)
    uncertain_count = sum(1 for u in transcript if u["uncertain"])
    if asr["blocks"]:
        if speech_count:
            prefix = (f"本机识别到 {speech_count} 段带时间语音（其中 {uncertain_count} 段字词存疑），"
                      f"命中 {len(speech_events)} 处明确提示、{len(context_events)} 处对白上下文区间。")
        else:
            prefix = "未识别到可靠语音。"
        if model_index == len(models):
            prefix += "部分音段未能完成语音识别。"
        mode = "speech+acoustic"
    else:
        prefix = "本机语音识别不可用。" if asr["attempts"] else "未安装本地语音模型。"
        mode = "acoustic"
    return finish(mode, f"{prefix}共保留 {len(peaks)} 个声音线索。", peaks, transcript,
                  speech_segments=speech_count, speech_cues=len(speech_events),
                  speech_context=len(context_events), uncertain_segments=uncertain_count,
                  duration=round(length, 3))
