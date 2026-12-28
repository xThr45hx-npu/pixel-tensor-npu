package io.github.xthr45hx.lfmstudio;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.app.ActivityManager;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Insets;
import android.net.ConnectivityManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.webkit.WebResourceRequest;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;

/** One screen: get the model, start it, then the server's own chat page. */
public final class MainActivity extends Activity {
    private static final String HOME = "http://127.0.0.1:" + ModelService.PORT + "/";
    private LinearLayout panel; private TextView text; private ProgressBar bar; private Button go, stop, report; private WebView web;
    private boolean loaded, have;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        FrameLayout root = new FrameLayout(this); int pad = (int) (24 * getResources().getDisplayMetrics().density);
        panel = new LinearLayout(this); panel.setOrientation(LinearLayout.VERTICAL); panel.setGravity(Gravity.CENTER_VERTICAL); panel.setPadding(pad, pad, pad, pad);
        TextView title = new TextView(this); title.setText("LFM Studio"); title.setTextSize(28); panel.addView(title);
        text = new TextView(this); text.setTextSize(16); text.setPadding(0, pad / 2, 0, pad / 2); panel.addView(text);
        bar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal); bar.setMax(1000); panel.addView(bar);
        go = button("", v -> begin()); stop = button("Stop", v -> send(ModelService.STOP)); report = button("Show report", v -> report());
        ScrollView s = new ScrollView(this); s.setFillViewport(true); s.addView(panel); root.addView(s);
        web = new WebView(this); web.setVisibility(View.GONE); root.addView(web); page();
        root.setOnApplyWindowInsetsListener((v, i) -> {
            Insets n = i.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
            v.setPadding(n.left, n.top, n.right, n.bottom); return WindowInsets.CONSUMED; });
        setContentView(root);
        getOnBackInvokedDispatcher().registerOnBackInvokedCallback(0, () -> moveTaskToBack(true));     // back keeps the model loaded
        if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) requestPermissions(new String[] { Manifest.permission.POST_NOTIFICATIONS }, 0);
    }

    private Button button(String s, View.OnClickListener l) { Button b = new Button(this); b.setText(s); b.setOnClickListener(l); panel.addView(b); return b; }

    @SuppressLint("SetJavaScriptEnabled")
    private void page() {
        web.getSettings().setJavaScriptEnabled(true); web.getSettings().setDomStorageEnabled(true); web.getSettings().setAllowFileAccess(false);
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest r) {
                if (r.getUrl().toString().startsWith(HOME)) return false;
                String s = r.getUrl().getScheme();
                if ("https".equals(s) || "http".equals(s)) try { startActivity(new Intent(Intent.ACTION_VIEW, r.getUrl())); } catch (android.content.ActivityNotFoundException e) { /* no browser */ }
                return true;
            }
            // the page keeps the access token in its settings: put this app's there
            @Override public void onPageFinished(WebView v, String url) {
                if (url.startsWith(HOME)) v.evaluateJavascript("db.set.tok='" + ModelService.token(MainActivity.this) + "';store();ping()", null);
            }
        });
    }

    @Override protected void onStart() { super.onStart(); have = ModelService.files(this).complete(); ModelService.listener = this::show; show(); web.onResume(); }
    @Override protected void onStop() { ModelService.listener = null; web.onPause(); super.onStop(); }
    @Override protected void onDestroy() { web.destroy(); super.onDestroy(); }

    private void show() {
        ModelService.State s = ModelService.state; boolean ready = s == ModelService.State.READY, busy = s == ModelService.State.DOWNLOADING || s == ModelService.State.LOADING;
        if (ready && !loaded) { web.loadUrl(HOME); loaded = true; } else if (!ready && loaded) { web.loadUrl("about:blank"); loaded = false; }
        web.setVisibility(ready ? View.VISIBLE : View.GONE); panel.setVisibility(ready ? View.GONE : View.VISIBLE);
        if (!busy && !ready && !have) have = ModelService.files(this).complete();
        bar.setVisibility(busy ? View.VISIBLE : View.GONE); bar.setIndeterminate(s != ModelService.State.DOWNLOADING || ModelService.total == 0);
        if (ModelService.total > 0) bar.setProgress((int) (ModelService.got * 1000 / ModelService.total));
        go.setVisibility(busy ? View.GONE : View.VISIBLE); stop.setVisibility(busy ? View.VISIBLE : View.GONE);
        boolean some = ModelService.folder(this).isDirectory(); go.setText(have ? "Start the model" : some ? "Continue download" : "Download the model");
        if (busy) text.setText(ModelService.line());
        else if (s == ModelService.State.FAILED) text.setText(ModelService.detail);
        else text.setText(have ? "LFM2.5-8B-A1B is on this phone." : "LFM2.5-8B-A1B runs on this phone's NPU. It is a 7.7 GB download, once. Nothing you write leaves the phone.");
    }

    private void send(String a) { Intent i = new Intent(this, ModelService.class).setAction(a); if (a.equals(ModelService.STOP)) startService(i); else startForegroundService(i); }

    private ActivityManager.MemoryInfo memory() { ActivityManager.MemoryInfo m = new ActivityManager.MemoryInfo(); getSystemService(ActivityManager.class).getMemoryInfo(m); return m; }

    /** Says what does not fit before the wait, and lets the user go on: the limits are measured on one phone model only. */
    private void begin() {
        ActivityManager.MemoryInfo m = memory(); StringBuilder w = new StringBuilder();
        if (!Build.SOC_MODEL.contains("G6")) w.append("This model is built for the Tensor G6 (Pixel 11). This phone reports \"").append(Build.SOC_MODEL).append("\", so it will probably not start.\n\n");
        if (m.totalMem < 14_000_000_000L) w.append("It was tested on phones with 16 GB of memory. This one has ").append(ModelService.gb(m.totalMem)).append(".\n\n");
        if (have) { if (m.availMem < 7_000_000_000L) w.append("It needs about 7 GB of free memory and ").append(ModelService.gb(m.availMem)).append(" is free. Close other apps, and any model server in Termux, first.\n\n"); }
        else if (getSystemService(ConnectivityManager.class).isActiveNetworkMetered()) w.append("You are not on free Wi-Fi: 7.7 GB would go over a paid connection.\n\n");
        String a = have ? ModelService.START : ModelService.DOWNLOAD;
        if (w.length() == 0) { send(a); return; }
        new AlertDialog.Builder(this).setTitle("Before you go on").setMessage(w.toString().trim()).setNegativeButton("Cancel", null).setPositiveButton("Go on anyway", (d, x) -> send(a)).show();
    }

    private void report() {
        ActivityManager.MemoryInfo m = memory();
        String r = "LFM Studio 0.1, " + Build.MODEL + ", " + Build.SOC_MODEL + ", Android " + Build.VERSION.RELEASE + " (" + Build.DISPLAY + ")\nmemory: " + ModelService.gb(m.availMem) + " free of " + ModelService.gb(m.totalMem)
            + "\nstate: " + ModelService.state + " " + ModelService.detail + "\n\n" + ModelService.log();
        new AlertDialog.Builder(this).setTitle("Report").setMessage(r).setNegativeButton("Close", null)
            .setPositiveButton("Copy", (d, x) -> getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("LFM Studio report", r))).show();
    }
}
