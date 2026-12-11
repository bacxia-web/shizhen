package com.shiguang.frames;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.net.Uri;
import android.os.Build;
import android.os.SystemClock;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.function.BooleanSupplier;
import ai.onnxruntime.OrtException;

/**
 * Decodes a video track in presentation order with MediaCodec. Seeking with MediaMetadataRetriever
 * re-decodes a whole group of pictures for every requested time; walking a time window once lets the
 * analyzer look at several frames per second (and every frame around a promising moment) for about
 * the cost of playing the clip.
 */
final class SequentialFrames implements AutoCloseable {
    interface Wanted { boolean test(long ptsUs); }
    interface Sink { void accept(long ptsUs, Bitmap frame) throws IOException, OrtException; }

    /** Decoder problems; the analyzer falls back to MediaMetadataRetriever when it sees one. */
    static final class Failure extends IOException {
        Failure(String message, Throwable cause) { super(message, cause); }
    }

    private static final int YCBCR_P010 = 0x36;
    private static final long TIMEOUT_US = 8_000L, STALL_MS = 8_000L;

    private final MediaExtractor extractor = new MediaExtractor();
    private final MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
    private final int rotation, maxEdge;
    private MediaCodec codec;
    private boolean fullRange, bt709, pq;

    SequentialFrames(Context context, Uri uri, int rotation, int maxEdge) throws Failure {
        this.rotation = ((rotation % 360) + 360) % 360;
        this.maxEdge = maxEdge;
        try {
            extractor.setDataSource(context, uri, null);
            int track = -1;
            for (int i = 0; i < extractor.getTrackCount(); i++) {
                String mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME);
                if (mime != null && mime.startsWith("video/")) { track = i; break; }
            }
            if (track < 0) throw new IOException("no video track");
            extractor.selectTrack(track);
            MediaFormat format = extractor.getTrackFormat(track);
            readColor(format);
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
            boolean hdr = Build.VERSION.SDK_INT >= 31 && format.containsKey(MediaFormat.KEY_COLOR_TRANSFER)
                    && (format.getInteger(MediaFormat.KEY_COLOR_TRANSFER) == MediaFormat.COLOR_TRANSFER_ST2084
                    || format.getInteger(MediaFormat.KEY_COLOR_TRANSFER) == MediaFormat.COLOR_TRANSFER_HLG);
            String mime = format.getString(MediaFormat.KEY_MIME);
            if (hdr) {
                // Ask for SDR output where the decoder can tone-map; otherwise read the 10-bit planes.
                MediaFormat request = new MediaFormat(format);
                request.setInteger(MediaFormat.KEY_COLOR_TRANSFER_REQUEST, MediaFormat.COLOR_TRANSFER_SDR_VIDEO);
                codec = configured(mime, request);
            }
            if (codec == null) codec = configured(mime, format);
            if (codec == null) throw new IOException("no decoder for " + mime);
        } catch (IOException | RuntimeException e) {
            close();
            throw new Failure("sequential decoder unavailable", e);
        }
    }

    private static MediaCodec configured(String mime, MediaFormat format) throws IOException {
        MediaCodec candidate = MediaCodec.createDecoderByType(mime);
        try {
            candidate.configure(format, null, null, 0);
            candidate.start();
            return candidate;
        } catch (RuntimeException e) {
            candidate.release();
            return null;
        }
    }

    private void readColor(MediaFormat format) {
        if (format.containsKey(MediaFormat.KEY_COLOR_RANGE))
            fullRange = format.getInteger(MediaFormat.KEY_COLOR_RANGE) == MediaFormat.COLOR_RANGE_FULL;
        if (format.containsKey(MediaFormat.KEY_COLOR_TRANSFER)) {
            pq = format.getInteger(MediaFormat.KEY_COLOR_TRANSFER) == MediaFormat.COLOR_TRANSFER_ST2084;
        }
        if (format.containsKey(MediaFormat.KEY_COLOR_STANDARD)) {
            int standard = format.getInteger(MediaFormat.KEY_COLOR_STANDARD);
            bt709 = standard == MediaFormat.COLOR_STANDARD_BT709 || standard == MediaFormat.COLOR_STANDARD_BT2020;
        } else if (format.containsKey(MediaFormat.KEY_HEIGHT) && format.containsKey(MediaFormat.KEY_WIDTH)) {
            bt709 = Math.min(format.getInteger(MediaFormat.KEY_WIDTH), format.getInteger(MediaFormat.KEY_HEIGHT)) >= 720;
        }
    }

    /**
     * Delivers wanted frames whose timestamps fall within [fromUs, toUs], in presentation order.
     * Exceptions thrown by the sink propagate unchanged; codec problems become {@link Failure}.
     */
    void decode(long fromUs, long toUs, Wanted wanted, Sink sink, BooleanSupplier cancelled)
            throws IOException, OrtException {
        boolean inputDone = false;
        try {
            codec.flush();
            extractor.seekTo(fromUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
        } catch (RuntimeException e) { throw new Failure("seek failed", e); }
        long lastProgress = SystemClock.elapsedRealtime();
        while (!cancelled.getAsBoolean()) {
            Bitmap frame = null;
            long pts;
            boolean finished;
            try {
                if (!inputDone) {
                    int in = codec.dequeueInputBuffer(TIMEOUT_US);
                    if (in >= 0) {
                        ByteBuffer buffer = codec.getInputBuffer(in);
                        int size = buffer == null ? -1 : extractor.readSampleData(buffer, 0);
                        if (size < 0) {
                            codec.queueInputBuffer(in, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                            inputDone = true;
                        } else {
                            codec.queueInputBuffer(in, 0, size, extractor.getSampleTime(), 0);
                            extractor.advance();
                        }
                    }
                }
                int out = codec.dequeueOutputBuffer(info, TIMEOUT_US);
                if (out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) { readColor(codec.getOutputFormat()); continue; }
                if (out < 0) {
                    if (SystemClock.elapsedRealtime() - lastProgress > STALL_MS) throw new IOException("decoder stalled");
                    continue;
                }
                lastProgress = SystemClock.elapsedRealtime();
                pts = info.presentationTimeUs;
                boolean end = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                finished = end || pts > toUs;
                try {
                    long clamped = Math.max(0L, pts);
                    if (info.size > 0 && (fromUs == 0 || pts >= fromUs) && pts <= toUs && wanted.test(clamped)) {
                        Image image = codec.getOutputImage(out);
                        if (image == null) throw new IOException("decoder gives no readable image");
                        try { frame = convert(image); } finally { image.close(); }
                        if (frame == null) throw new IOException("unsupported output format");
                        pts = clamped;
                    }
                } finally { codec.releaseOutputBuffer(out, false); }
            } catch (IOException | RuntimeException e) {
                throw new Failure("sequential decode failed", e);
            }
            if (frame != null) {
                try { sink.accept(pts, frame); } finally { frame.recycle(); }
            }
            if (finished) return;
        }
    }

    /** Converts a YUV 4:2:0 output image to a display-oriented ARGB bitmap no larger than maxEdge. */
    private Bitmap convert(Image image) {
        int format = image.getFormat();
        if (format != ImageFormat.YUV_420_888 && format != YCBCR_P010) return null;
        boolean wide = format == YCBCR_P010;
        // Let MediaMetadataRetriever tone-map raw 10-bit PQ HDR if the codec did not convert to SDR.
        if (wide && pq) return null;
        Rect crop = image.getCropRect();
        int cw = crop.width(), ch = crop.height(), left = crop.left, top = crop.top;
        if (cw < 2 || ch < 2) return null;
        boolean sideways = rotation == 90 || rotation == 270;
        int rw = sideways ? ch : cw, rh = sideways ? cw : ch;
        float scale = Math.min(1f, maxEdge / (float) Math.max(rw, rh));
        int ow = Math.max(1, Math.round(rw * scale)), oh = Math.max(1, Math.round(rh * scale));
        Image.Plane[] planes = image.getPlanes();
        ByteBuffer y = planes[0].getBuffer(), u = planes[1].getBuffer(), v = planes[2].getBuffer();
        int yRow = planes[0].getRowStride(), yPixel = planes[0].getPixelStride();
        int uRow = planes[1].getRowStride(), uPixel = planes[1].getPixelStride();
        int vRow = planes[2].getRowStride(), vPixel = planes[2].getPixelStride();
        int high = wide ? 1 : 0;  // little-endian 16-bit samples keep the top bits in the second byte
        boolean average = scale < .5f;
        float kr = bt709 ? 1.5748f : 1.402f, kgu = bt709 ? .1873f : .3441f, kgv = bt709 ? .4681f : .7141f,
                kb = bt709 ? 1.8556f : 1.772f;
        float yScale = fullRange ? 1f : 255f / 219f, cScale = fullRange ? 1f : 255f / 224f;
        int yOffset = fullRange ? 0 : 16;
        int[] pixels = new int[ow * oh];
        float step = 1f / scale;
        for (int oy = 0; oy < oh; oy++) {
            for (int ox = 0; ox < ow; ox++) {
                int dx = Math.min(rw - 1, (int) ((ox + .5f) * step)), dy = Math.min(rh - 1, (int) ((oy + .5f) * step));
                int sx, sy;
                switch (rotation) {
                    case 90: sx = dy; sy = ch - 1 - dx; break;
                    case 180: sx = cw - 1 - dx; sy = ch - 1 - dy; break;
                    case 270: sx = cw - 1 - dy; sy = dx; break;
                    default: sx = dx; sy = dy;
                }
                sx = Math.max(0, Math.min(cw - 2, sx)) + left;
                sy = Math.max(0, Math.min(ch - 2, sy)) + top;
                int luma = y.get(sy * yRow + sx * yPixel + high) & 255;
                if (average) {
                    luma += (y.get(sy * yRow + (sx + 1) * yPixel + high) & 255)
                            + (y.get((sy + 1) * yRow + sx * yPixel + high) & 255)
                            + (y.get((sy + 1) * yRow + (sx + 1) * yPixel + high) & 255);
                    luma = (luma + 2) >> 2;
                }
                int cx = sx >> 1, cy = sy >> 1;
                float cb = ((u.get(cy * uRow + cx * uPixel + high) & 255) - 128) * cScale;
                float cr = ((v.get(cy * vRow + cx * vPixel + high) & 255) - 128) * cScale;
                float l = (luma - yOffset) * yScale;
                int r = clamp(l + kr * cr), g = clamp(l - kgu * cb - kgv * cr), b = clamp(l + kb * cb);
                pixels[oy * ow + ox] = 0xff000000 | (r << 16) | (g << 8) | b;
            }
        }
        return Bitmap.createBitmap(pixels, ow, oh, Bitmap.Config.ARGB_8888);
    }

    private static int clamp(float value) { return value <= 0 ? 0 : value >= 255 ? 255 : (int) (value + .5f); }

    private boolean closed;

    @Override public void close() {
        if (closed) return;
        closed = true;
        if (codec != null) {
            try { codec.stop(); } catch (RuntimeException ignored) { }
            codec.release();
            codec = null;
        }
        extractor.release();
    }
}
