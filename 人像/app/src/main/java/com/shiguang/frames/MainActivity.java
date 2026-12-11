package com.shiguang.frames;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.OpenableColumns;
import android.util.Log;
import android.util.LruCache;
import android.view.View;
import android.view.WindowInsets;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

public final class MainActivity extends Activity {
    private static final String HOST = "app.shiguang.invalid";
    private static final String ORIGIN = "https://" + HOST;
    private static final int PICK_VIDEO = 41;

    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService analysis = Executors.newFixedThreadPool(2);
    private final ExecutorService previews = Executors.newSingleThreadExecutor();
    private final ExecutorService saves = Executors.newSingleThreadExecutor();
    private final AtomicInteger detailGeneration = new AtomicInteger();
    private final List<JSONObject> earlyEvents = new ArrayList<>();
    private final LruCache<String, byte[]> images = new LruCache<String, byte[]>(32 * 1024 * 1024) {
        @Override protected int sizeOf(String key, byte[] value) { return value.length; }
    };
    private volatile Scan current, pending;
    private WebView web;
    private boolean loaded;

    private final class Scan {
        final Uri uri;
        final String id = UUID.randomUUID().toString();
        final PortraitAnalyzer analyzer;
        final VideoFrames frames;
        final Set<Long> saving = Collections.synchronizedSet(new HashSet<>());
        final Set<Long> saved = Collections.synchronizedSet(new HashSet<>());
        volatile String name;
        volatile long durationMs;
        Scan(Uri source) {
            uri = source;
            frames = new VideoFrames(MainActivity.this, source);
            analyzer = new PortraitAnalyzer(MainActivity.this, source);
        }
        boolean live() { return this == current || this == pending; }
    }

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        FrameLayout container = new FrameLayout(this);
        container.setBackgroundColor(Color.rgb(248, 245, 238));
        // Android 15 draws target-35 apps edge to edge. Keep interactive controls outside system bars.
        if (android.os.Build.VERSION.SDK_INT >= 35) {
            container.setOnApplyWindowInsetsListener((view, insets) -> {
                android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
                view.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return insets;
            });
        }
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR | View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);
        web = new WebView(this);
        web.setBackgroundColor(Color.rgb(248, 245, 238));
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setAllowFileAccess(false);
        web.getSettings().setAllowContentAccess(false);
        web.getSettings().setSupportMultipleWindows(false);
        web.setWebViewClient(new LocalPage());
        web.addJavascriptInterface(new Bridge(), "Native");
        container.addView(web);
        setContentView(container);
        if (android.os.Build.VERSION.SDK_INT >= 33) {
            getOnBackInvokedDispatcher().registerOnBackInvokedCallback(
                    android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT, this::handleBack);
        }
        web.loadUrl(ORIGIN + "/index.html");
    }

    private final class LocalPage extends WebViewClient {
        @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) { return true; }
        @Override public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
            Uri uri = request.getUrl();
            String path = uri.getPath();
            if (!"https".equals(uri.getScheme()) || !HOST.equals(uri.getHost()) || path == null) return missing();
            if (path.startsWith("/frame/")) {
                byte[] data = images.get(path);
                return data == null ? missing() : new WebResourceResponse("image/jpeg", null, new ByteArrayInputStream(data));
            }
            if (!path.matches("/[A-Za-z0-9_.-]+")) return missing();
            if (!(path.endsWith(".html") || path.endsWith(".js") || path.endsWith(".css") || path.endsWith(".woff2") || path.endsWith(".svg"))) return missing();
            String mime = path.endsWith(".js") ? "application/javascript" : path.endsWith(".css") ? "text/css"
                    : path.endsWith(".woff2") ? "font/woff2" : path.endsWith(".svg") ? "image/svg+xml" : "text/html";
            try { return new WebResourceResponse(mime, "UTF-8", getAssets().open(path.substring(1))); }
            catch (IOException e) { return missing(); }
        }
        private WebResourceResponse missing() {
            return new WebResourceResponse("text/plain", "UTF-8", 404, "Not found", Collections.emptyMap(), new ByteArrayInputStream(new byte[0]));
        }
        @Override public void onPageFinished(WebView view, String url) {
            if (!url.equals(ORIGIN + "/index.html")) return;
            loaded = true;
            for (JSONObject event : earlyEvents) deliver(event);
            earlyEvents.clear();
        }
    }

    private final class Bridge {
        @JavascriptInterface public void pickVideo() { main.post(() -> {
            try {
                Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType("video/*");
                intent.putExtra(Intent.EXTRA_LOCAL_ONLY, true);
                startActivityForResult(intent, PICK_VIDEO);
            } catch (ActivityNotFoundException e) { error(null, "pick", "没有找到系统文件选择器。"); }
        }); }
        @JavascriptInterface public void cancelScan() { main.post(() -> {
            Scan s = current;
            stopScans();
            if (s != null) emit(event("cancelled", s));
        }); }
        @JavascriptInterface public void openFrame(String id, long base) { requestDetail(id, base, 0); }
        @JavascriptInterface public void shiftFrame(String id, long base, int offset) { requestDetail(id, base, offset); }
        @JavascriptInterface public void saveFrame(String id, long index) {
            Scan s = lookup(id);
            if (s == null || index < 0 || !s.saving.add(index)) return;
            saves.execute(() -> {
                try {
                    if (!s.saved.contains(index)) {
                        s.frames.save(index);
                        s.saved.add(index);
                    }
                    if (s == current) emit(event("saved", s, "index", index, "album", "拾帧"));
                } catch (Exception | OutOfMemoryError e) {
                    if (s == current) emit(event("error", s, "action", "save", "index", index,
                            "message", explanation(e, "保存失败，请检查手机储存空间。")));
                } finally { s.saving.remove(index); }
            });
        }
        @JavascriptInterface public void focusFace(String id, long index, float x, float y) {
            main.post(() -> {
                Scan s = lookup(id);
                if (s == null) return;
                if (!(x >= 0 && x <= 1 && y >= 0 && y <= 1)) { error(s, "focus", "请点一下画面里主角的脸。"); return; }
                if (pending != null) pending.analyzer.cancel();
                Scan next = new Scan(s.uri);
                pending = next;
                run(next, new PortraitAnalyzer.Target(index, x, y), s);
            });
        }
    }

    private void requestDetail(String id, long base, int offset) {
        Scan s = lookup(id);
        if (s == null || base < 0 || Math.abs((long)offset) > 100000) return;
        int generation = detailGeneration.incrementAndGet();
        previews.execute(() -> {
            if (generation != detailGeneration.get() || current != s) return;
            try {
                VideoFrames.Position pos = s.frames.neighbor(base, offset);
                String path = "/frame/" + s.id + "/detail-" + pos.timeUs;
                if (images.get(path) == null) images.put(path, s.frames.preview(pos.timeUs));
                if (generation == detailGeneration.get() && current == s)
                    emit(event("detail", s, "baseIndex", base, "index", pos.timeUs, "timeMs", pos.timeUs / 1000.0,
                            "offset", pos.offset, "requestedOffset", offset, "atStart", pos.first, "atEnd", pos.last, "url", ORIGIN + path));
            } catch (Exception | OutOfMemoryError e) {
                if (generation == detailGeneration.get() && current == s)
                    emit(event("error", s, "action", "detail", "baseIndex", base, "requestedOffset", offset,
                            "message", explanation(e, "无法读取这帧，请试试其他候选。")));
            }
        });
    }

    private Scan lookup(String id) {
        Scan s = current;
        return s != null && s.id.equals(id) ? s : null;
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != PICK_VIDEO || result != RESULT_OK || data == null) return;
        Uri uri = data.getData();
        if (uri == null || !"content".equals(uri.getScheme())) { error(null, "pick", "请从本机选择一个视频文件。"); return; }
        stopScans();
        Scan next = new Scan(uri);
        current = next;
        run(next, null, null);
    }

    private void run(Scan s, PortraitAnalyzer.Target target, Scan previous) {
        analysis.execute(() -> {
            try {
                s.name = displayName(s.uri);
                s.durationMs = s.frames.durationMs();
                if (s.durationMs <= 0) throw new IOException("视频时长无法读取。");
                if (!s.live()) return;
                if (previous == null) emit(startEvent(s));
                s.analyzer.run(target, (picks, percent) -> {
                    if (!s.live()) return;
                    JSONArray candidates = candidateImages(s, picks);
                    JSONArray more = new JSONArray();
                    if (percent >= 100) {
                        for (List<PortraitAnalyzer.Pick> group : s.analyzer.additionalGroups())
                            more.put(candidateImages(s, group));
                    }
                    JSONObject update = event("results", s, "candidates", candidates, "moreGroups", more,
                            "progress", Math.max(0, Math.min(100, percent)) / 100.0, "done", percent >= 100);
                    main.post(() -> {
                        if (!s.live()) return;
                        if (s == pending) {
                            if (candidates.length() == 0) {
                                if (percent >= 100) { pending = null; error(previous, "focus", "未找到匹配的候选，可以重新点选主角。"); }
                                return;
                            }
                            pending = null;
                            current = s;
                            previous.analyzer.cancel();
                            detailGeneration.incrementAndGet();
                            deliver(startEvent(s));
                        }
                        deliver(update);
                    });
                });
            } catch (Exception | LinkageError | OutOfMemoryError e) {
                Log.w("Shiguang", "Local scan failed", e);
                main.post(() -> {
                    if (!s.live()) return;
                    if (s == pending) { pending = null; error(previous, "focus", explanation(e, "未能识别点选的人脸。")); }
                    else {
                        if (s.durationMs <= 0) deliver(startEvent(s));
                        error(s, "scan", explanation(e, "视频分析失败，请换一个本地视频重试。"));
                    }
                });
            }
        });
    }

    private JSONArray candidateImages(Scan s, List<PortraitAnalyzer.Pick> picks) {
        JSONArray candidates = new JSONArray();
        for (PortraitAnalyzer.Pick pick : picks) {
            String path = "/frame/" + s.id + "/pick-" + pick.timeUs;
            images.put(path, pick.jpeg);
            candidates.put(object("index", pick.timeUs, "timeMs", pick.timeUs / 1000.0, "url", ORIGIN + path, "faceCount", pick.faceCount));
        }
        return candidates;
    }

    private static JSONObject startEvent(Scan s) {
        return event("start", s, "name", s.name != null ? s.name : "本地视频", "durationMs", s.durationMs);
    }
    private String displayName(Uri uri) {
        try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst() && c.getString(0) != null) return c.getString(0);
        } catch (RuntimeException ignored) { }
        return "本地视频";
    }

    private void stopScans() {
        Scan old = current, queued = pending;
        current = null;
        pending = null;
        detailGeneration.incrementAndGet();
        if (old != null) old.analyzer.cancel();
        if (queued != null) queued.analyzer.cancel();
        images.evictAll();
    }

    private static String explanation(Throwable e, String fallback) {
        return e instanceof IOException && e.getMessage() != null && e.getMessage().matches("(?s).*\\p{IsHan}.*") ? e.getMessage() : fallback;
    }
    private static JSONObject object(Object... entries) {
        JSONObject result = new JSONObject();
        try {
            for (int i = 0; i < entries.length; i += 2) result.put((String) entries[i], entries[i+1]);
        } catch (JSONException e) { throw new IllegalArgumentException(e); }
        return result;
    }
    private static JSONObject event(String type, Scan s, Object... entries) {
        JSONObject value = object(entries);
        try { value.put("type", type); if (s != null) value.put("sessionId", s.id); }
        catch (JSONException e) { throw new IllegalArgumentException(e); }
        return value;
    }
    private void error(Scan s, String action, String text) { emit(event("error", s, "action", action, "message", text)); }
    private void emit(JSONObject e) { main.post(() -> deliver(e)); }
    private void deliver(JSONObject event) {
        if (isDestroyed() || isFinishing()) return;
        if (!loaded) { earlyEvents.add(event); return; }
        String id = event.optString("sessionId", "");
        if (!id.isEmpty() && !"cancelled".equals(event.optString("type")) && lookup(id) == null) return;
        String type = event.optString("type");
        if ("start".equals(type)) web.setKeepScreenOn(true);
        if ("cancelled".equals(type) || ("results".equals(type) && event.optBoolean("done"))
                || ("error".equals(type) && "scan".equals(event.optString("action")))) web.setKeepScreenOn(false);
        web.evaluateJavascript("window.receiveNative && window.receiveNative(" + event.toString() + ")", null);
    }

    @Override public void onBackPressed() { handleBack(); }

    private void handleBack() {
        web.evaluateJavascript("Boolean(window.handleBack && window.handleBack())", result -> {
            if (!"true".equals(result)) finish();
        });
    }

    @Override protected void onDestroy() {
        stopScans();
        analysis.shutdownNow();
        previews.shutdownNow();
        saves.shutdown();
        web.removeJavascriptInterface("Native");
        web.destroy();
        super.onDestroy();
    }
}
