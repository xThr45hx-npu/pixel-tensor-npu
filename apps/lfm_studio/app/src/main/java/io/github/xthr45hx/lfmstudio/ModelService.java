package io.github.xthr45hx.lfmstudio;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ServiceInfo;
import android.graphics.drawable.Icon;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.SecureRandom;
import java.util.ArrayDeque;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/** Downloads the model and runs lfm_serve (the C server, a program of its own) while the user chats. */
public final class ModelService extends Service {
    enum State { IDLE, DOWNLOADING, LOADING, READY, FAILED }
    static final int PORT = 8112;                    // not 8102: a server started by hand in Termux may be using that
    static final String DOWNLOAD = "download", START = "start", STOP = "stop";
    private static final int NOTE = 1;

    static volatile State state = State.IDLE;
    static volatile String detail = "";
    static volatile long got, total;
    static Runnable listener;                        // the visible activity; main thread only
    private static final ArrayDeque<String> LOG = new ArrayDeque<>();
    private static final Handler MAIN = new Handler(Looper.getMainLooper());

    private ModelFiles files;
    private volatile Process server;
    private volatile boolean stopping;
    private Thread worker;

    static File folder(Context c) { return new File(c.getNoBackupFilesDir(), "lfm25"); }
    static ModelFiles files(Context c) { return new ModelFiles(folder(c), "https://huggingface.co"); }

    /** Only this app may ask the server: other apps on the phone can reach 127.0.0.1 too. */
    static synchronized String token(Context c) {
        SharedPreferences p = c.getSharedPreferences("server", MODE_PRIVATE); String t = p.getString("token", null);
        if (t == null) {
            byte[] b = new byte[24]; new SecureRandom().nextBytes(b); StringBuilder s = new StringBuilder(); for (byte x : b) s.append(String.format("%02x", x));
            t = s.toString(); p.edit().putString("token", t).commit();
        }
        return t;
    }

    static void log(String s) { synchronized (LOG) { if (LOG.size() >= 500) LOG.removeFirst(); LOG.addLast(s); } }
    static String log() { synchronized (LOG) { return String.join("\n", LOG); } }

    @Override public IBinder onBind(Intent i) { return null; }

    @Override public int onStartCommand(Intent i, int flags, int id) {
        String a = i == null || i.getAction() == null ? STOP : i.getAction();
        if (a.equals(STOP)) { halt(); return START_NOT_STICKY; }
        startForeground(NOTE, note(), ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
        if (worker != null && worker.isAlive()) return START_NOT_STICKY;
        stopping = false; files = files(this);
        set(a.equals(DOWNLOAD) ? State.DOWNLOADING : State.LOADING, "");
        worker = new Thread(a.equals(DOWNLOAD) ? this::download : this::serve, "model"); worker.start();
        return START_NOT_STICKY;
    }

    private void halt() {
        stopping = true; if (files != null) files.cancel();
        Process p = server; if (p != null) p.destroy();
        if (worker == null || !worker.isAlive()) end(State.IDLE, "");
    }

    @Override public void onDestroy() {
        stopping = true; if (files != null) files.cancel(); Process p = server; if (p != null) p.destroyForcibly();
        super.onDestroy();
    }

    private void set(State s, String d) {
        state = s; detail = d;
        MAIN.post(() -> { if (s != State.IDLE && s != State.FAILED) getSystemService(NotificationManager.class).notify(NOTE, note()); if (listener != null) listener.run(); });
    }

    private void end(State s, String d) { state = s; detail = d; MAIN.post(() -> { stopForeground(STOP_FOREGROUND_REMOVE); stopSelf(); if (listener != null) listener.run(); }); }

    private void download() {
        PowerManager.WakeLock w = getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "lfmstudio:download");
        w.acquire(TimeUnit.HOURS.toMillis(12)); String bad = null;
        try {
            List<ModelFiles.Entry> l = files.list(); total = ModelFiles.total(l); long left = total - files.onDisk(l);
            long free = folder(this).getUsableSpace(), need = left + 1_000_000_000L;      // leave the phone 1 GB
            if (free < need) throw new IOException("Not enough storage: " + gb(need) + " needed, " + gb(free) + " free.");
            if (stopping) throw new IOException("stopped");
            Thread t = new Thread(() -> { try { while (true) { got = files.have.get(); set(State.DOWNLOADING, ""); Thread.sleep(1000); } } catch (InterruptedException e) { /* done */ } });
            t.start(); try { files.download(l); } finally { t.interrupt(); t.join(); }
        } catch (Exception e) { bad = e.getMessage() == null ? e.toString() : e.getMessage(); log("download: " + e); } finally { w.release(); }
        if (stopping) end(State.IDLE, ""); else if (bad != null) end(State.FAILED, bad + " Tap Continue download to go on where it stopped."); else end(State.IDLE, "");
    }

    private void serve() {
        String bad = null;
        try {
            sweep();
            if (portTaken()) throw new IOException("Port " + PORT + " is in use by another app.");
            File d = folder(this);
            ProcessBuilder b = new ProcessBuilder(getApplicationInfo().nativeLibraryDir + "/liblfm_serve.so", "--port", "" + PORT, "--ctx", "32768",
                "--progs", "onecall/progs", "--pf", "onecall/pf", "--assets", "onecall/assets", "--long-progs", "onecall/progsL", "--long-pf", "onecall/pfL");
            b.directory(d).redirectErrorStream(true); Map<String, String> e = b.environment(); e.remove("LD_PRELOAD");
            e.put("LFM_KERNELS", "Tensor_G6_kernels"); e.put("LD_LIBRARY_PATH", "/system/lib64:/vendor/lib64");
            e.put("G6_TRANSPORT", "tachyon");              // an app has no direct access: do not even try, it only prints a scary trace
            e.put("LFM_TOKEN", token(this)); e.put("LFM_QUIT_MS", "1800000");   // half an hour without the page open: give the memory back
            log("--- start " + new java.util.Date()); long t0 = System.nanoTime();
            Process p = server = b.start(); if (stopping) p.destroy();
            try (BufferedReader r = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
                for (String s; (s = r.readLine()) != null; ) {
                    log(s);
                    if (s.contains("] listening on ") && !stopping) { log(String.format("--- loaded in %.0f s", (System.nanoTime() - t0) / 1e9)); set(State.READY, ""); }
                }
            }
            int rc = p.waitFor(); log("--- ended with code " + rc);
            if (!stopping && rc != 0) bad = state == State.READY ? "The model stopped (code " + rc + "). Android may have needed the memory." : "The model did not start (code " + rc + ").";
        } catch (Exception e) { bad = e.getMessage() == null ? e.toString() : e.getMessage(); log("server: " + e); }
        server = null; end(bad == null || stopping ? State.IDLE : State.FAILED, bad == null || stopping ? "" : bad);
    }

    /** A server left over from an app process that Android ended still holds 6 GB. */
    private void sweep() throws InterruptedException {
        File[] l = new File("/proc").listFiles(); if (l == null) return; boolean any = false;
        for (File f : l) {
            if (!f.getName().matches("[0-9]+")) continue;
            try { if (new String(Files.readAllBytes(new File(f, "cmdline").toPath()), StandardCharsets.UTF_8).split("\0")[0].endsWith("/liblfm_serve.so")) {
                log("ending a left-over server, process " + f.getName()); android.os.Process.killProcess(Integer.parseInt(f.getName())); any = true; } }
            catch (IOException e) { /* gone, or not ours */ }
        }
        if (any) Thread.sleep(2000);
    }

    private static boolean portTaken() { try (Socket s = new Socket()) { s.connect(new InetSocketAddress("127.0.0.1", PORT), 500); return true; } catch (IOException e) { return false; } }

    static String gb(long n) { return String.format("%.1f GB", n / 1e9); }

    static String line() {
        switch (state) {
            case DOWNLOADING: return total > 0 ? "Downloading: " + gb(got) + " of " + gb(total) : "Reading the file list";
            case LOADING: return "Loading the model, about a minute";
            case READY: return "The model is ready";
            default: return "";
        }
    }

    private Notification note() {
        NotificationManager m = getSystemService(NotificationManager.class);
        m.createNotificationChannel(new NotificationChannel("model", "Model", NotificationManager.IMPORTANCE_LOW));
        PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class), PendingIntent.FLAG_IMMUTABLE);
        PendingIntent stop = PendingIntent.getService(this, 1, new Intent(this, ModelService.class).setAction(STOP), PendingIntent.FLAG_IMMUTABLE);
        Notification.Builder b = new Notification.Builder(this, "model").setSmallIcon(android.R.drawable.stat_notify_chat).setContentTitle("LFM Studio").setContentText(line())
            .setContentIntent(open).setOngoing(true).setOnlyAlertOnce(true)
            .addAction(new Notification.Action.Builder((Icon) null, "Stop", stop).build());
        if (state == State.DOWNLOADING && total > 0) b.setProgress(1000, (int) (got * 1000 / total), false);
        return b.build();
    }
}
