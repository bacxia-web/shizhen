package com.shiguang.frames;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.Environment;
import android.provider.MediaStore;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.Arrays;

/** Original presentation timestamps keep neighbor navigation correct for variable frame rates. */
final class VideoFrames {
    static final class Position {
        final long timeUs;
        final int offset;
        final boolean first, last;
        Position(long timeUs, int offset, boolean first, boolean last) {
            this.timeUs = timeUs;
            this.offset = offset;
            this.first = first;
            this.last = last;
        }
    }

    private final Context context;
    private final Uri uri;

    VideoFrames(Context context, Uri uri) {
        this.context = context;
        this.uri = uri;
    }

    private MediaMetadataRetriever open() throws IOException {
        MediaMetadataRetriever reader = new MediaMetadataRetriever();
        try {
            reader.setDataSource(context, uri);
            return reader;
        } catch (RuntimeException e) {
            reader.release();
            throw new IOException("无法打开这个视频，请从本机相册重新选择。", e);
        }
    }

    long durationMs() throws IOException {
        try (MediaMetadataRetriever reader = open()) {
            String value = reader.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
            if (value == null || !"yes".equals(reader.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_VIDEO)))
                throw new IOException("这个文件没有可读取的视频轨道。");
            return Long.parseLong(value);
        }
    }

    // Read only the group of samples around the chosen frame rather than indexing the entire file.
    Position neighbor(long requestedUs, int offset) throws IOException {
        MediaExtractor extractor = new MediaExtractor();
        try {
            extractor.setDataSource(context, uri, null);
            int track = -1;
            for (int i = 0; i < extractor.getTrackCount(); ++i) {
                String mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME);
                if (mime != null && mime.startsWith("video/")) { track = i; break; }
            }
            if (track < 0) throw new IOException("没有可浏览的视频轨道。");
            extractor.selectTrack(track);
            // Decoder order can differ from display order, so sort by presentation timestamp.
            long margin = 1_100_000L + Math.abs((long) offset) * 125_000L;
            while (true) {
                long from = Math.max(0, requestedUs - margin);
                extractor.seekTo(from, MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
                long[] times = new long[256];
                int used = 0;
                boolean ended = false;
                do {
                    long t = extractor.getSampleTime();
                    if (t < 0) { ended = true; break; }
                    // Stop only at a keyframe after the desired window (also covers B-frames).
                    if (t > requestedUs + margin &&
                        (extractor.getSampleFlags() & MediaExtractor.SAMPLE_FLAG_SYNC) != 0) break;
                    if (used == times.length) times = Arrays.copyOf(times, used * 2);
                    times[used++] = t;
                    if (!extractor.advance()) { ended = true; break; }
                } while (!Thread.currentThread().isInterrupted());
                if (used == 0 || Thread.currentThread().isInterrupted()) throw new IOException("无法读取相邻帧。");
                Arrays.sort(times, 0, used);
                int count = 1;
                for (int i = 1; i < used; i++) if (times[i] != times[count-1]) times[count++] = times[i];
                int base = Arrays.binarySearch(times, 0, count, requestedUs);
                if (base < 0) {
                    int right = -base - 1;
                    if (right == 0) base = 0;
                    else if (right == count || requestedUs - times[right-1] <= times[right] - requestedUs) base = right-1;
                    else base = right;
                }
                int target = base + offset;
                if ((target <= 0 && from > 0) || (target >= count - 1 && !ended)) {
                    margin *= 2;
                    continue;
                }
                target = Math.max(0, Math.min(count - 1, target));
                return new Position(times[target], target - base, from == 0 && target == 0, ended && target == count - 1);
            }
        } finally { extractor.release(); }
    }

    byte[] preview(long timeUs) throws IOException {
        try (MediaMetadataRetriever reader = open()) {
            Bitmap b = reader.getScaledFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST, 1080, 1080);
            if (b == null) throw new IOException("这帧暂时无法解码，请看附近的一帧。");
            try (ByteArrayOutputStream out = new ByteArrayOutputStream()) {
                if (!b.compress(Bitmap.CompressFormat.JPEG, 89, out)) throw new IOException("预览生成失败。");
                return out.toByteArray();
            } finally { b.recycle(); }
        }
    }

    void save(long timeUs) throws IOException {
        try (MediaMetadataRetriever reader = open()) {
            Bitmap b = reader.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST);
            if (b == null) throw new IOException("这帧无法保存，请看附近的一帧。");
            try { writeImage(b, timeUs); }
            finally { b.recycle(); }
        }
    }

    private void writeImage(Bitmap bitmap, long timeUs) throws IOException {
        ContentResolver resolver = context.getContentResolver();
        ContentValues values = new ContentValues();
        values.put(MediaStore.Images.Media.DISPLAY_NAME, "拾帧_" + System.currentTimeMillis() + "_" + timeUs / 1000 + ".jpg");
        values.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
        values.put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/拾帧");
        values.put(MediaStore.Images.Media.IS_PENDING, 1);
        Uri output = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
        if (output == null) throw new IOException("相册无法创建文件，请检查剩余空间。");
        boolean published = false;
        try {
            try (OutputStream stream = resolver.openOutputStream(output)) {
                if (stream == null || !bitmap.compress(Bitmap.CompressFormat.JPEG, 95, stream))
                    throw new IOException("照片写入失败，请检查剩余空间。");
            }
            values.clear();
            values.put(MediaStore.Images.Media.IS_PENDING, 0);
            if (resolver.update(output, values, null, null) != 1) throw new IOException("相册未能保存照片。");
            published = true;
        } finally {
            if (!published) resolver.delete(output, null, null);
        }
    }
}
