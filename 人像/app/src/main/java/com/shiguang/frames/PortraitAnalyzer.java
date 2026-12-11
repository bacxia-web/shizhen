package com.shiguang.frames;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.SystemClock;
import android.util.Log;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import ai.onnxruntime.OrtException;

public final class PortraitAnalyzer {
    public interface Listener { void onUpdate(List<Pick> picks, int percent); }
    public static final class Target {
        public final long timeUs;
        public final float x, y;
        public Target(long timeUs, float x, float y) { this.timeUs = timeUs; this.x = x; this.y = y; }
    }
    public static final class FaceBox {
        public final float left, top, right, bottom;
        FaceBox(PortraitVision.Face f, int w, int h) {
            left = clip(f.x / w); top = clip(f.y / h);
            right = clip((f.x + f.width) / w); bottom = clip((f.y + f.height) / h);
        }
    }
    public static final class Pick {
        public final long timeUs;
        public final byte[] jpeg;
        public final int faceCount;
        public final List<FaceBox> faces;
        Pick(long timeUs, byte[] jpeg, List<FaceBox> faces) {
            this.timeUs = timeUs; this.jpeg = jpeg; this.faces = Collections.unmodifiableList(faces);
            faceCount = faces.size();
        }
    }

    private static final String TAG = "Shiguang";
    private static final int MAX_PICKS = 12, PREVIEW_EDGE = 512;
    private static final long OPENING_US = 5_000_000L;
    private static final long OPENING_STEP_US = 180_000L;
    private static final long MIN_BODY_STEP_US = 200_000L;
    private static final int TARGET_BODY_SAMPLES = 650;
    private static final long FINE_STEP_US = 80_000L;
    private static final long ACTION_RADIUS_US = 600_000L;
    private static final int MAX_ACTION_CENTERS = 18;
    private static final long TRANSITION_MIN_US = 250_000L, TRANSITION_MAX_US = 2_400_000L;

    private static final class Sample {
        final Pick pick;
        final PortraitVision.Expression expression;
        final float[] picture;
        final float quality;
        final float stability;
        float transition;
        float novelty;
        Sample(Pick pick, PortraitVision.Expression expression, float[] picture, float quality, float stability) {
            this.pick = pick; this.expression = expression; this.picture = picture;
            this.quality = quality; this.stability = stability;
        }
        float score() { return quality + .24f * transition + .09f * novelty; }
        float interest() { return quality + .42f * transition + .16f * novelty; }
    }

    private static final class Segment {
        final long startUs, endUs, stepUs;
        Segment(long startUs, long endUs, long stepUs) {
            this.startUs = startUs; this.endUs = endUs; this.stepUs = stepUs;
        }
    }

    private static final class Window {
        long startUs, endUs;
        Window(long startUs, long endUs) { this.startUs = startUs; this.endUs = endUs; }
    }

    private final Context context;
    private final Uri video;
    private final TreeMap<Long, Sample> samples = new TreeMap<>();
    private final HashSet<Long> attempted = new HashSet<>();
    private volatile boolean cancelled;
    private volatile List<List<Pick>> extras = Collections.emptyList();
    private long lastUpdateMs;
    private boolean emittedFirst;
    private boolean decodedAny;

    public PortraitAnalyzer(Context context, Uri video) {
        this.context = context.getApplicationContext();
        this.video = video;
    }

    public synchronized void cancel() {
        cancelled = true;
        extras = Collections.emptyList();
    }

    /** Final-only additional batches, disjoint from each other and the recommended twelve. */
    public List<List<Pick>> additionalGroups() { return extras; }

    public void run(Target target, Listener listener) throws IOException {
        if (cancelled) return;
        SequentialFrames sequential = null;
        try (MediaMetadataRetriever reader = new MediaMetadataRetriever()) {
            reader.setDataSource(context, video);
            long durationUs = 1000L * metadata(reader, MediaMetadataRetriever.METADATA_KEY_DURATION, 0);
            if (durationUs <= 0) throw new IOException("无法读取视频时长，请换一段本机视频。");
            long frames = metadata(reader, MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT, 0);
            long frameUs = frames > 0 ? Math.max(1, durationUs / frames) : 33_333L;
            long end = Math.max(0, durationUs - Math.min(durationUs, frameUs));
            int rotation = (int) metadata(reader, MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION, 0);
            try (PortraitVision vision = new PortraitVision(context.getAssets())) {
                float[] reference = target == null ? null : reference(reader, vision, target);
                // Count the tapped frame as a candidate even when the sampling grid misses it.
                if (target != null) {
                    observeAt(reader, vision, target.timeUs, frameUs, reference);
                    publish(listener, 2, false);
                }
                sequential = openSequential(rotation);

                // Phase 1 (0..72%): dense opening burst first, then contiguous whole-video segments
                // visited end-and-middle first so streaming results appear quickly and never miss
                // brief expressions in the first seconds or at the end.
                List<Segment> segments = discoverySegments(end, frameUs);
                long totalDuration = Math.max(1L, end);
                long scannedDuration = 0;
                for (int i = 0; i < segments.size() && !cancelled; i++) {
                    Segment seg = segments.get(i);
                    long segSpan = Math.max(1L, seg.endUs - seg.startUs);
                    long baseScanned = scannedDuration;
                    sequential = scanSegment(sequential, reader, vision, seg, frameUs, reference,
                            pts -> {
                                long covered = baseScanned + Math.max(0L, Math.min(segSpan, pts - seg.startUs));
                                int pct = Math.max(1, Math.min(72, Math.round(72f * covered / totalDuration)));
                                publish(listener, pct, false);
                            });
                    scannedDuration += segSpan;
                    int pct = Math.max(1, Math.min(72, Math.round(72f * scannedDuration / totalDuration)));
                    publish(listener, pct, false);
                }
                if (cancelled) return;

                // Phase 2 (72..99%): locate promising short actions (including the opening) and
                // walk each window at ~12 fps to lock onto the best candid frame.
                recomputeBaselineAndMetrics();
                List<Window> windows = actionWindows(end, frameUs);
                long fineStep = Math.max(frameUs, FINE_STEP_US);
                for (int i = 0; i < windows.size() && !cancelled; i++) {
                    Window w = windows.get(i);
                    Segment seg = new Segment(w.startUs, w.endUs, fineStep);
                    int idx = i;
                    sequential = scanSegment(sequential, reader, vision, seg, frameUs, reference,
                            pts -> {
                                float frac = (idx + Math.max(0f, Math.min(1f,
                                        (pts - w.startUs) / (float) Math.max(1L, w.endUs - w.startUs))))
                                        / Math.max(1, windows.size());
                                publish(listener, 72 + Math.round(27f * frac), false);
                            });
                    publish(listener, 72 + Math.round(27f * (i + 1) / Math.max(1, windows.size())), false);
                }
                if (cancelled) return;
                if (!decodedAny) throw new IOException("手机无法解码这段视频，请尝试其他视频。");
                if (samples.isEmpty() && target != null) throw new IOException("这段视频里没有找到所选人物的可用画面。");
                publish(listener, 100, true);
            }
        } catch (OrtException e) {
            throw new IOException("本地人像模型运行失败，请重新打开应用。", e);
        } catch (IllegalArgumentException | SecurityException e) {
            throw new IOException("无法读取所选视频，请从本机相册重新选择。", e);
        } finally {
            if (sequential != null) sequential.close();
            samples.clear();
            attempted.clear();
        }
    }

    private interface ProgressTick { void onPts(long ptsUs); }

    private SequentialFrames openSequential(int rotation) {
        try {
            return new SequentialFrames(context, video, rotation, PREVIEW_EDGE);
        } catch (SequentialFrames.Failure e) {
            Log.i(TAG, "Sequential decoder unavailable, using retriever fallback", e);
            return null;
        }
    }

    private SequentialFrames scanSegment(SequentialFrames sequential, MediaMetadataRetriever reader,
                                         PortraitVision vision, Segment seg, long frameUs,
                                         float[] reference, ProgressTick tick)
            throws IOException, OrtException {
        long[] lastKept = {-1L};
        if (sequential != null) {
            try {
                sequential.decode(seg.startUs, seg.endUs,
                        pts -> wanted(pts, seg.endUs, seg.stepUs, frameUs, lastKept[0]),
                        (pts, bmp) -> {
                            lastKept[0] = pts;
                            observeBitmap(vision, pts, frameUs, bmp, reference);
                            tick.onPts(pts);
                        },
                        () -> cancelled);
                return sequential;
            } catch (SequentialFrames.Failure e) {
                Log.w(TAG, "Sequential decode failed mid-scan, switching to retriever fallback", e);
                sequential.close();
                sequential = null;
            }
        }
        // Fallback when MediaCodec is unavailable or fails on an unsupported track.
        long fallbackStep = seg.endUs <= OPENING_US
                ? Math.max(seg.stepUs, 300_000L)
                : seg.stepUs <= FINE_STEP_US
                    ? Math.max(seg.stepUs, 150_000L)
                    : Math.max(seg.stepUs, 1_100_000L);
        long start = lastKept[0] >= 0 ? lastKept[0] + fallbackStep : seg.startUs;
        for (long t = start; t <= seg.endUs && !cancelled; t += fallbackStep) {
            observeAt(reader, vision, t, frameUs, reference);
            tick.onPts(t);
        }
        if (!cancelled && seg.endUs > start) {
            observeAt(reader, vision, seg.endUs, frameUs, reference);
            tick.onPts(seg.endUs);
        }
        return null;
    }

    private boolean wanted(long pts, long endUs, long stepUs, long frameUs, long lastKept) {
        if (attempted.contains(bucket(pts, frameUs))) return false;
        if (lastKept < 0) return true;
        if (pts - lastKept >= stepUs) return true;
        return endUs - pts < frameUs && pts - lastKept >= stepUs / 2;
    }

    private static List<Segment> discoverySegments(long end, long frameUs) {
        ArrayList<Segment> result = new ArrayList<>();
        long openingEnd = Math.min(end, OPENING_US);
        long openStep = Math.max(frameUs, OPENING_STEP_US);
        result.add(new Segment(0L, openingEnd, openStep));
        if (end <= openingEnd) return result;

        long rem = end - openingEnd;
        long bodyStep = Math.max(frameUs, Math.max(MIN_BODY_STEP_US, rem / TARGET_BODY_SAMPLES));
        int count = (int) Math.max(1, Math.min(12, Math.round(rem / 24_000_000.0)));
        Segment[] body = new Segment[count];
        for (int i = 0; i < count; i++) {
            long s = openingEnd + Math.round((double) rem * i / count);
            long e = openingEnd + Math.round((double) rem * (i + 1) / count);
            body[i] = new Segment(s, e, bodyStep);
        }
        for (int idx : segmentOrder(count)) result.add(body[idx]);
        return result;
    }

    /** Visits the ending segment first, then breadth-first midpoints across remaining segments. */
    private static List<Integer> segmentOrder(int count) {
        ArrayList<Integer> order = new ArrayList<>(count);
        if (count <= 0) return order;
        order.add(count - 1);
        if (count == 1) return order;
        ArrayDeque<int[]> queue = new ArrayDeque<>();
        queue.add(new int[]{-1, count - 1});
        while (!queue.isEmpty()) {
            int[] span = queue.remove();
            if (span[1] - span[0] <= 1) continue;
            int mid = span[0] + (span[1] - span[0]) / 2;
            order.add(mid);
            queue.add(new int[]{span[0], mid});
            queue.add(new int[]{mid, span[1]});
        }
        return order;
    }

    private List<Window> actionWindows(long end, long frameUs) {
        if (samples.isEmpty()) return Collections.emptyList();
        ArrayList<Sample> ordered = new ArrayList<>(samples.values());
        ordered.sort(Comparator.comparingDouble(Sample::interest).reversed());

        ArrayList<Long> centers = new ArrayList<>(MAX_ACTION_CENTERS);
        // Always refine up to 2 promising moments from the opening 5 seconds so brief shy glances
        // right at the start are checked near frame-by-frame even on long videos.
        int openingCount = 0;
        for (Sample s : ordered) {
            if (s.pick.timeUs > OPENING_US) continue;
            if (farEnough(centers, s.pick.timeUs, 1_000_000L)) {
                centers.add(s.pick.timeUs);
                if (++openingCount >= 2) break;
            }
        }
        for (Sample s : ordered) {
            if (centers.size() >= MAX_ACTION_CENTERS) break;
            if (farEnough(centers, s.pick.timeUs, 1_100_000L)) centers.add(s.pick.timeUs);
        }
        if (centers.isEmpty()) return Collections.emptyList();

        ArrayList<Window> raw = new ArrayList<>(centers.size());
        long radius = Math.max(frameUs * 6, ACTION_RADIUS_US);
        for (long c : centers) {
            raw.add(new Window(Math.max(0L, c - radius), Math.min(end, c + radius)));
        }
        raw.sort(Comparator.comparingLong(w -> w.startUs));
        ArrayList<Window> merged = new ArrayList<>(raw.size());
        for (Window w : raw) {
            if (!merged.isEmpty() && w.startUs <= merged.get(merged.size() - 1).endUs + 400_000L) {
                Window prev = merged.get(merged.size() - 1);
                prev.endUs = Math.max(prev.endUs, w.endUs);
            } else {
                merged.add(w);
            }
        }
        return merged;
    }

    private static boolean farEnough(List<Long> existing, long t, long minGapUs) {
        for (long e : existing) if (Math.abs(e - t) < minGapUs) return false;
        return true;
    }

    private static long metadata(MediaMetadataRetriever reader, int key, long fallback) {
        String text = reader.extractMetadata(key);
        if (text == null) return fallback;
        try { return Long.parseLong(text); } catch (NumberFormatException bad) { return fallback; }
    }

    private static long bucket(long timeUs, long frameUs) {
        return timeUs / Math.max(15_000L, frameUs / 2);
    }

    private static Bitmap decode(MediaMetadataRetriever reader, long timeUs) {
        return reader.getScaledFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST, PREVIEW_EDGE, PREVIEW_EDGE);
    }

    private float[] reference(MediaMetadataRetriever reader, PortraitVision vision, Target target)
            throws IOException, OrtException {
        Bitmap bitmap = decode(reader, target.timeUs);
        if (bitmap == null) throw new IOException("无法读取这张人物参考图，请换一张。");
        try {
            float x = target.x * bitmap.getWidth(), y = target.y * bitmap.getHeight();
            PortraitVision.Face chosen = null;
            for (PortraitVision.Face f : vision.faces(bitmap)) {
                if (f.contains(x, y) && (chosen == null || f.width * f.height < chosen.width * chosen.height)) {
                    chosen = f;
                }
            }
            if (chosen == null) throw new IOException("没有在点击处找到人脸，请点在她脸部中央。");
            return PortraitVision.appearance(new PortraitVision.Image(bitmap), chosen);
        } finally { bitmap.recycle(); }
    }

    private void observeAt(MediaMetadataRetriever reader, PortraitVision vision, long t, long frameUs,
                           float[] reference) throws IOException, OrtException {
        if (cancelled || attempted.contains(bucket(t, frameUs))) return;
        Bitmap bitmap = decode(reader, t);
        if (bitmap == null) {
            attempted.add(bucket(t, frameUs));
            return;
        }
        try {
            observeBitmap(vision, t, frameUs, bitmap, reference);
        } finally { bitmap.recycle(); }
    }

    private void observeBitmap(PortraitVision vision, long t, long frameUs, Bitmap bitmap, float[] reference)
            throws IOException, OrtException {
        if (cancelled || !attempted.add(bucket(t, frameUs))) return;
        decodedAny = true;
        PortraitVision.Image image = new PortraitVision.Image(bitmap);
        List<PortraitVision.Face> faces = vision.faces(bitmap);
        PortraitVision.Face subject = null;
        ArrayList<FaceBox> boxes = new ArrayList<>();
        float best = -1;
        for (PortraitVision.Face f : faces) {
            boxes.add(new FaceBox(f, image.width, image.height));
            float area = clip((float) Math.sqrt(f.width * f.height / (image.width * image.height)));
            float centrality = 1 - Math.abs(2 * (f.x + .5f * f.width) / image.width - 1);
            float weight = .7f * area + .15f * centrality + .15f * f.confidence;
            if (reference != null) {
                float likeness = PortraitVision.similarity(reference, PortraitVision.appearance(image, f));
                if (likeness < .48f) continue;
                weight = likeness + .02f * weight;
            }
            if (weight > best) { best = weight; subject = f; }
        }
        if (subject == null) return;
        float[] signature = picture(image);
        PortraitVision.Expression expr = vision.inspect(image, subject);
        // Prefer genuine warmth, natural 3/4 turns and shy head tilts over stiff neutral faces,
        // extreme unreadable 90-degree profiles, or tiny distant faces; mild motion blur stays fine.
        float awkward = expr.probabilities[0] + expr.probabilities[1] + expr.probabilities[2];
        float engagement = .22f * expr.probabilities[3] + .075f * expr.probabilities[6]
                - .14f * awkward - .04f * expr.probabilities[5];
        float absYaw = Math.abs(expr.yaw);
        float turn = absYaw <= .42f ? absYaw / .42f : Math.max(0f, 1f - (absYaw - .42f) / .38f);
        float profilePenalty = clip((.24f - expr.eyeSpread) / .16f);
        float pose = .085f * turn
                + .035f * clip(Math.abs(expr.roll) * 2.5f)
                + .045f * clip(Math.abs(expr.pitch) * 6f)
                - .12f * profilePenalty;
        float faceSize = (float) Math.sqrt(subject.width * subject.height / (image.width * image.height));
        float faceScale = clip((faceSize - .055f) / .13f);
        float tinyPenalty = clip((.085f - faceSize) / .045f);
        float exposure = 1 - clip((Math.abs(expr.light - 128) - 66) / 60);
        float readable = clip(expr.clarity / 5f);
        float quality = .65f + engagement + pose + .07f * faceScale - .14f * tinyPenalty
                + .065f * exposure + .04f * readable + .03f * subject.confidence - .20f * (1 - readable);
        float stability = clip(1f - .7f * tinyPenalty - .6f * profilePenalty);
        ByteArrayOutputStream data = new ByteArrayOutputStream(14000);
        if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 80, data)) throw new IOException("无法生成候选缩略图。");
        samples.put(t, new Sample(new Pick(t, data.toByteArray(), boxes), expr, signature, quality, stability));
    }

    private static float[] picture(PortraitVision.Image image) {
        float[] result = new float[64];
        for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) {
            result[y * 8 + x] = PortraitVision.gray(image.at((2 * x + 1) * image.width / 16,
                    (2 * y + 1) * image.height / 16)) / 255f;
        }
        return result;
    }

    /**
     * Updates windowed short-action transition (immune to dense local sampling) and novelty
     * relative to the subject's typical resting face in this video.
     */
    private void recomputeBaselineAndMetrics() {
        if (samples.isEmpty()) return;
        PortraitVision.Expression baseline = computeBaseline();
        long[] probes = {-450_000L, -1_050_000L, 450_000L, 1_050_000L};
        for (Sample s : samples.values()) {
            long t = s.pick.timeUs;
            float movement = 0;
            for (long offset : probes) {
                long target = t + offset;
                Map.Entry<Long, Sample> lo = samples.floorEntry(target);
                Map.Entry<Long, Sample> hi = samples.ceilingEntry(target);
                movement = Math.max(movement, transitionToward(s, lo));
                movement = Math.max(movement, transitionToward(s, hi));
            }
            s.transition = movement * s.stability;
            if (baseline != null) {
                float awkward = s.expression.probabilities[0] + s.expression.probabilities[1] + s.expression.probabilities[2];
                float readable = clip(s.expression.clarity / 5f);
                float raw = clip(expressionDistance(s.expression, baseline) * .85f);
                s.novelty = raw * readable * (1f - clip(awkward * 1.5f)) * s.stability;
            } else {
                s.novelty = 0;
            }
        }
    }

    private float transitionToward(Sample s, Map.Entry<Long, Sample> entry) {
        if (entry == null) return 0;
        long dt = Math.abs(entry.getKey() - s.pick.timeUs);
        if (dt < TRANSITION_MIN_US || dt > TRANSITION_MAX_US) return 0;
        Sample other = entry.getValue();
        float change = expressionDistance(s.expression, other.expression);
        // Exclude hard scene cuts and avoid rewarding a dull neutral frame right before a smile.
        float continuity = 1 - clip((meanDifference(s.picture, other.picture) - .14f) * 4f);
        float peak = clip(1f - Math.max(0f, other.quality - s.quality) * 4.5f);
        return clip(change * 1.15f) * continuity * peak;
    }

    private PortraitVision.Expression computeBaseline() {
        int n = samples.size();
        if (n < 8 || samples.lastKey() - samples.firstKey() < 2_500_000L) return null;
        ArrayList<Sample> list = new ArrayList<>(samples.values());
        int stride = Math.max(1, n / 120);
        int m = (n + stride - 1) / stride;
        float[] buf = new float[m];
        float[] probs = new float[7];
        for (int k = 0; k < 7; k++) {
            int j = 0;
            for (int i = 0; i < n; i += stride) buf[j++] = list.get(i).expression.probabilities[k];
            probs[k] = median(buf, j);
        }
        float[] detail = new float[64];
        for (int k = 0; k < 64; k++) {
            int j = 0;
            for (int i = 0; i < n; i += stride) buf[j++] = list.get(i).expression.detail[k];
            detail[k] = median(buf, j);
        }
        int j = 0; for (int i = 0; i < n; i += stride) buf[j++] = list.get(i).expression.yaw;
        float yaw = median(buf, j);
        j = 0; for (int i = 0; i < n; i += stride) buf[j++] = list.get(i).expression.roll;
        float roll = median(buf, j);
        j = 0; for (int i = 0; i < n; i += stride) buf[j++] = list.get(i).expression.pitch;
        float pitch = median(buf, j);
        j = 0; for (int i = 0; i < n; i += stride) buf[j++] = list.get(i).expression.mouthWidth;
        float mouth = median(buf, j);
        return new PortraitVision.Expression(probs, detail, yaw, roll, pitch, .45f, mouth, 128f, 10f);
    }

    private static float median(float[] values, int count) {
        Arrays.sort(values, 0, count);
        return (count & 1) == 1 ? values[count / 2] : .5f * (values[count / 2 - 1] + values[count / 2]);
    }

    private static float meanDifference(float[] a, float[] b) {
        float sum = 0;
        for (int i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
        return sum / a.length;
    }

    private static float expressionDistance(PortraitVision.Expression a, PortraitVision.Expression b) {
        float categories = 0;
        for (int i = 0; i < a.probabilities.length; i++) categories += Math.abs(a.probabilities[i] - b.probabilities[i]);
        return .28f * categories
                + .38f * clip(Math.abs(a.yaw - b.yaw) * 1.8f)
                + .14f * clip(Math.abs(a.roll - b.roll) * 2.5f)
                + .18f * clip(Math.abs(a.pitch - b.pitch) * 5f)
                + .18f * clip(Math.abs(a.mouthWidth - b.mouthWidth) * 2.5f)
                + .48f * clip(meanDifference(a.detail, b.detail) * 1.05f);
    }

    private static float distinctness(Sample a, Sample b) {
        float composition = meanDifference(a.picture, b.picture);
        return expressionDistance(a.expression, b.expression) + .24f * composition;
    }

    private void publish(Listener listener, int percent, boolean force) {
        if (cancelled) return;
        long now = SystemClock.elapsedRealtime();
        boolean firstCandidate = !emittedFirst && !samples.isEmpty();
        if (!force && !firstCandidate && now - lastUpdateMs < 450 && lastUpdateMs != 0) return;
        lastUpdateMs = now;
        if (!samples.isEmpty()) emittedFirst = true;

        recomputeBaselineAndMetrics();
        ArrayList<Sample> pool = new ArrayList<>(samples.values());
        ArrayList<Pick> picks = new ArrayList<>();
        float[] closest = new float[pool.size()];
        Arrays.fill(closest, 1f);
        // Keeping the same greedy order makes the first page consistent with live ranking.
        int limit = force ? MAX_PICKS * 5 : MAX_PICKS;
        while (picks.size() < limit) {
            int best = -1;
            float highest = -Float.MAX_VALUE;
            for (int i = 0; i < pool.size(); i++) {
                if (closest[i] < .065f) continue;
                float value = pool.get(i).score() - .38f * Math.max(0, 1 - closest[i] / .44f);
                if (value > highest) { highest = value; best = i; }
            }
            if (best < 0) break;
            Sample selected = pool.get(best);
            picks.add(selected.pick);
            closest[best] = 0;
            for (int i = 0; i < pool.size(); i++) if (closest[i] >= .065f) {
                Sample other = pool.get(i);
                float composition = meanDifference(other.picture, selected.picture);
                float difference = expressionDistance(other.expression, selected.expression) + .24f * composition;
                long dt = Math.abs(other.pick.timeUs - selected.pick.timeUs);
                if (dt < 750_000L && ((difference < .46f && composition < .10f) || difference < .32f)) difference = 0;
                else if (dt < 2_000_000L && difference < .24f) difference = 0;
                closest[i] = Math.min(closest[i], difference);
            }
        }
        int firstPageLength = Math.min(MAX_PICKS, picks.size());
        if (force) {
            ArrayList<List<Pick>> groups = new ArrayList<>();
            for (int offset = firstPageLength; offset < picks.size(); offset += MAX_PICKS) {
                int end = Math.min(offset + MAX_PICKS, picks.size());
                groups.add(Collections.unmodifiableList(new ArrayList<>(picks.subList(offset, end))));
            }
            synchronized (this) {
                if (cancelled) return;
                extras = Collections.unmodifiableList(groups);
            }
        }
        listener.onUpdate(Collections.unmodifiableList(new ArrayList<>(picks.subList(0, firstPageLength))), percent);
    }

    private static float clip(float value) { return Math.max(0, Math.min(1, value)); }
}
