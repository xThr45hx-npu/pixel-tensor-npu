package io.github.xthr45hx.lfmstudio;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * The model folder: what models/lfm2_onecall/get_model.sh does, inside the app. A file gets its real name only once its checksum is right, so
 * what is there is good, and a broken-off download goes on where it stopped. No Android classes in here: test/ModelFilesTest.java runs on a PC.
 */
final class ModelFiles {
    static final String REPO = "xThr45hx/LFM2.5-8B-A1B-Tensor_G6";
    private static final Pattern WANTED = Pattern.compile("onecall/.+|Tensor_G6_kernels/.+|[^/]+\\.gguf");
    private static final Pattern NEXT = Pattern.compile("<([^>]+)>;\\s*rel=\"next\"");
    private static final String LIST = "files.json", DONE = "model_complete";

    static final class Entry {
        final String path, sum; final long size; final boolean sha256;   // sum: SHA-256 of large files, else git's blob SHA-1
        Entry(String path, long size, String sum, boolean sha256) { this.path = path; this.size = size; this.sum = sum; this.sha256 = sha256; }
    }

    private final File dir; private final String hub;
    private volatile boolean stop;                  // one object, one download: never cleared
    final AtomicLong have = new AtomicLong();       // bytes on disk, counted while downloading

    ModelFiles(File dir, String hub) { this.dir = dir; this.hub = hub; }

    void cancel() { stop = true; }

    /** Everything was downloaded and checked, and every file still has its size. */
    boolean complete() {
        if (!new File(dir, DONE).isFile()) return false;
        try { for (Entry e : saved()) if (new File(dir, e.path).length() != e.size) return false; return true; }
        catch (IOException | JSONException e) { return false; }
    }

    /** The file list. Taken once and pinned to one version of the repository, so that a resumed download never mixes two. */
    List<Entry> list() throws IOException, JSONException {
        if (new File(dir, LIST).isFile()) { try { return saved(); } catch (JSONException e) { /* damaged: fetch it again */ } }
        String rev = new JSONObject(text(open(hub + "/api/models/" + REPO, 0))).getString("sha");
        if (!rev.matches("[0-9a-f]{40}")) throw new IOException("unexpected version name from Hugging Face");
        JSONArray files = new JSONArray();
        for (String url = hub + "/api/models/" + REPO + "/tree/" + rev + "?recursive=true"; url != null; ) {
            HttpURLConnection c = open(url, 0); JSONArray page = new JSONArray(text(c)); String link = c.getHeaderField("Link"); url = null;
            if (link != null) { Matcher m = NEXT.matcher(link); if (m.find()) url = m.group(1); }
            for (int i = 0; i < page.length(); ++i) {
                JSONObject o = page.getJSONObject(i); String p = o.getString("path");
                if (!o.getString("type").equals("file") || !WANTED.matcher(p).matches()) continue;
                JSONObject f = new JSONObject().put("path", p).put("size", o.getLong("size")), lfs = o.optJSONObject("lfs");
                files.put(lfs != null ? f.put("sha256", lfs.getString("oid")) : f.put("git", o.getString("oid")));
            }
        }
        if (files.length() == 0) throw new IOException("Hugging Face returned no model files");
        if (!dir.isDirectory() && !dir.mkdirs()) throw new IOException("cannot make " + dir);
        String all = new JSONObject().put("revision", rev).put("files", files).toString(); parse(all);
        File t = new File(dir, LIST + ".part"); Files.write(t.toPath(), all.getBytes(StandardCharsets.UTF_8)); rename(t, new File(dir, LIST));
        return saved();
    }

    static long total(List<Entry> l) { long n = 0; for (Entry e : l) n += e.size; return n; }

    long onDisk(List<Entry> l) {
        long n = 0;
        for (Entry e : l) { File f = new File(dir, e.path), p = part(e); n += f.isFile() ? Math.min(f.length(), e.size) : Math.min(p.length(), e.size); }
        return n;
    }

    void download(List<Entry> l) throws IOException, JSONException, InterruptedException {
        have.set(onDisk(l)); String rev = root().getString("revision");
        ExecutorService pool = Executors.newFixedThreadPool(4); List<Future<?>> jobs = new ArrayList<>();
        try {
            for (Entry e : l) jobs.add(pool.submit(() -> { fetch(e, rev); return null; }));
            for (Future<?> j : jobs) {
                try { j.get(); } catch (ExecutionException x) { throw x.getCause() instanceof IOException ? (IOException) x.getCause() : new IOException(x.getCause()); }
            }
        } finally { stop = true; pool.shutdownNow(); pool.awaitTermination(40, java.util.concurrent.TimeUnit.SECONDS); }
        Files.write(new File(dir, DONE).toPath(), (l.size() + " files checked\n").getBytes(StandardCharsets.UTF_8));
    }

    private void fetch(Entry e, String rev) throws IOException, InterruptedException {
        File f = new File(dir, e.path), p = part(e);
        if (f.isFile()) { if (f.length() == e.size) return; have.addAndGet(-Math.min(f.length(), e.size)); delete(f); }
        File up = f.getParentFile(); if (!up.isDirectory() && !up.mkdirs() && !up.isDirectory()) throw new IOException("cannot make " + up);
        IOException last = null;
        for (int bad = 0; bad < 6; ) {
            if (stop) throw new IOException("stopped");
            long before = p.length();
            try {
                if (before > e.size) { delete(p); before = 0; }
                if (before < e.size || e.size == 0) pull(e, rev, p, before);
                if (p.length() == e.size) {
                    if (sum(p, e).equals(e.sum)) { rename(p, f); return; }
                    have.addAndGet(-e.size); delete(p); throw new IOException("damaged download: " + e.path);
                }
                throw new IOException("the connection broke off");
            } catch (IOException x) {
                if (stop) throw x;
                last = x; if (p.length() > before) bad = 0; else ++bad;      // as long as it moves, go on
                Thread.sleep(1000L << Math.min(bad, 5));
            }
        }
        throw last;
    }

    private void pull(Entry e, String rev, File p, long from) throws IOException {
        StringBuilder u = new StringBuilder(hub + "/" + REPO + "/resolve/" + rev);
        for (String s : e.path.split("/")) u.append('/').append(URLEncoder.encode(s, "UTF-8").replace("+", "%20"));
        HttpURLConnection c = open(u.toString(), from);
        if (from > 0 && c.getResponseCode() != 206) { have.addAndGet(-from); from = 0; }     // no resume: from the start
        try (InputStream in = c.getInputStream(); FileOutputStream out = new FileOutputStream(p, from > 0)) {
            byte[] b = new byte[1 << 17]; long n = from;
            for (int k; (k = in.read(b)) > 0; ) {
                if (stop) throw new IOException("stopped");
                if ((n += k) > e.size) throw new IOException("more data than expected: " + e.path);
                out.write(b, 0, k); have.addAndGet(k);
            }
        } finally { c.disconnect(); }
    }

    private static HttpURLConnection open(String url, long from) throws IOException {
        HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
        c.setConnectTimeout(20000); c.setReadTimeout(30000); c.setRequestProperty("Accept-Encoding", "identity");
        if (from > 0) c.setRequestProperty("Range", "bytes=" + from + "-");
        int r = c.getResponseCode();
        if (r != 200 && r != 206) { c.disconnect(); throw new IOException("Hugging Face answered " + r); }
        return c;
    }

    private static String text(HttpURLConnection c) throws IOException {
        StringBuilder s = new StringBuilder();
        try (BufferedReader r = new BufferedReader(new InputStreamReader(c.getInputStream(), StandardCharsets.UTF_8))) {
            char[] b = new char[8192]; for (int k; (k = r.read(b)) > 0; ) s.append(b, 0, k);
        }
        return s.toString();
    }

    private static String sum(File f, Entry e) throws IOException {
        try (InputStream in = new FileInputStream(f)) {
            MessageDigest d = MessageDigest.getInstance(e.sha256 ? "SHA-256" : "SHA-1");
            if (!e.sha256) d.update(("blob " + e.size + "\0").getBytes(StandardCharsets.UTF_8));
            byte[] b = new byte[1 << 17]; for (int k; (k = in.read(b)) > 0; ) d.update(b, 0, k);
            StringBuilder s = new StringBuilder(); for (byte x : d.digest()) s.append(String.format("%02x", x)); return s.toString();
        } catch (java.security.NoSuchAlgorithmException x) { throw new IOException(x); }
    }

    private JSONObject root() throws IOException, JSONException { return new JSONObject(new String(Files.readAllBytes(new File(dir, LIST).toPath()), StandardCharsets.UTF_8)); }
    private List<Entry> saved() throws IOException, JSONException { return parse(root().toString()); }

    private static List<Entry> parse(String json) throws IOException, JSONException {
        JSONArray a = new JSONObject(json).getJSONArray("files"); List<Entry> l = new ArrayList<>();
        for (int i = 0; i < a.length(); ++i) {
            JSONObject o = a.getJSONObject(i); String p = o.getString("path");
            for (String s : p.split("/", -1)) if (s.isEmpty() || s.equals(".") || s.equals("..")) throw new IOException("unsafe file name: " + p);
            l.add(new Entry(p, o.getLong("size"), o.has("sha256") ? o.getString("sha256") : o.getString("git"), o.has("sha256")));
        }
        return l;
    }

    private File part(Entry e) { return new File(dir, e.path + ".part"); }
    private static void delete(File f) throws IOException { Files.deleteIfExists(f.toPath()); }
    private static void rename(File a, File b) throws IOException { Files.move(a.toPath(), b.toPath(), StandardCopyOption.REPLACE_EXISTING); }
}
