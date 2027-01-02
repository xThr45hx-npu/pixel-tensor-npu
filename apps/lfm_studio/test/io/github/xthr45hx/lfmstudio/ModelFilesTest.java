package io.github.xthr45hx.lfmstudio;

import com.sun.net.httpserver.HttpServer;
import java.io.File;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

/** The downloader against a small stand-in for Hugging Face that cuts connections off, damages a file and answers in pages. test/run.sh starts it. */
public final class ModelFilesTest {
    static final String REV = "0123456789abcdef0123456789abcdef01234567";
    static final Map<String, byte[]> HUB = new TreeMap<>(); static final Map<String, AtomicInteger> ASKED = new ConcurrentHashMap<>();
    static volatile String evil = ""; static final AtomicInteger resumed = new AtomicInteger();

    static String hex(String alg, byte[]... p) throws Exception { MessageDigest d = MessageDigest.getInstance(alg); for (byte[] b : p) d.update(b); StringBuilder s = new StringBuilder(); for (byte x : d.digest()) s.append(String.format("%02x", x)); return s.toString(); }
    static void check(boolean ok, String what) { if (!ok) { System.err.println("FAILED: " + what); System.exit(1); } System.out.println("ok: " + what); }

    static String item(String p, byte[] b, boolean big) throws Exception {
        String git = hex("SHA-1", ("blob " + b.length + "\0").getBytes(), b);
        return "{\"type\":\"file\",\"oid\":\"" + git + "\",\"size\":" + b.length + ",\"path\":\"" + p + "\"" + (big ? ",\"lfs\":{\"oid\":\"" + hex("SHA-256", b) + "\"}" : "") + "}";
    }

    public static void main(String[] a) throws Exception {
        Random r = new Random(1);
        for (String p : new String[] { "m.gguf", "onecall/progs/sp a/p1.bin", "onecall/pf/desc.bin", "Tensor_G6_kernels/manifest.txt", "onecall/empty.txt", "README.md", "other/x.gguf" }) {
            byte[] b = new byte[p.endsWith("empty.txt") ? 0 : p.endsWith("gguf") ? 3_000_000 : 40_000]; r.nextBytes(b); HUB.put(p, b); }
        HttpServer s = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0); s.setExecutor(Executors.newCachedThreadPool()); String hub = "http://127.0.0.1:" + s.getAddress().getPort();
        s.createContext("/", x -> {
            try {
                String u = x.getRequestURI().getPath(), q = x.getRequestURI().getQuery(), api = "/api/models/" + ModelFiles.REPO; byte[] out; int code = 200; int cut = -1;
                if (u.equals(api)) out = ("{\"sha\":\"" + REV + "\"}").getBytes();
                else if (u.equals(api + "/tree/" + REV)) {
                    boolean second = q.contains("cursor"); StringBuilder j = new StringBuilder("[{\"type\":\"directory\",\"oid\":\"x\",\"size\":0,\"path\":\"onecall\"}"); int n = 0;
                    for (Map.Entry<String, byte[]> e : HUB.entrySet()) if ((n++ >= 3) == second) j.append(',').append(item(e.getKey(), e.getValue(), e.getValue().length > 100_000));
                    if (second && !evil.isEmpty()) j.append(',').append(item(evil, new byte[1], false));
                    if (!second) x.getResponseHeaders().add("Link", "<" + hub + u + "?recursive=true&cursor=abc>; rel=\"next\"");
                    out = j.append(']').toString().getBytes();
                } else if (u.startsWith("/" + ModelFiles.REPO + "/resolve/")) { x.getResponseHeaders().add("Location", hub + "/cdn/" + x.getRequestURI().getRawPath().split("/" + REV + "/")[1]); x.sendResponseHeaders(302, -1); x.close(); return; }
                else {
                    String p = u.substring(5); out = HUB.get(p).clone(); int n = ASKED.computeIfAbsent(p, k -> new AtomicInteger()).incrementAndGet();
                    if (p.endsWith("desc.bin") && n == 1) out[7] ^= 1;                                            // damaged once
                    String g = x.getRequestHeaders().getFirst("Range");
                    if (g != null) { resumed.incrementAndGet(); out = Arrays.copyOfRange(out, Integer.parseInt(g.replaceAll("\\D", "")), out.length); code = 206; }
                    if (p.endsWith("gguf") && out.length > 1_000_000) cut = 1_000_000;                          // breaks off every megabyte
                }
                x.sendResponseHeaders(code, out.length == 0 ? -1 : out.length); if (out.length > 0) { OutputStream o = x.getResponseBody(); o.write(out, 0, cut < 0 ? out.length : cut); o.flush(); }
                x.close();
            } catch (Exception e) { x.close(); }
        });
        s.start();
        File dir = Files.createTempDirectory("lfm").toFile(); ModelFiles m = new ModelFiles(new File(dir, "a"), hub);
        check(!m.complete(), "nothing there is not complete");
        List<ModelFiles.Entry> l = m.list(); check(l.size() == 5, "5 of 7 files wanted, over two pages"); check(ModelFiles.total(l) == 3_120_000 && m.onDisk(l) == 0, "sizes");
        m.download(l);
        check(m.complete(), "complete"); check(resumed.get() >= 2, "a cut connection goes on where it stopped (" + resumed + " times)"); check(ASKED.get("onecall/pf/desc.bin").get() == 2, "a damaged file is fetched again");
        for (ModelFiles.Entry e : l) check(Arrays.equals(Files.readAllBytes(new File(dir, "a/" + e.path).toPath()), HUB.get(e.path)), "same bytes: " + e.path);
        check(m.have.get() == 3_120_000, "progress ends at the total: " + m.have); check(!new File(dir, "a/README.md").exists(), "nothing unwanted");
        Files.write(new File(dir, "a/onecall/pf/desc.bin").toPath(), new byte[3]); m = new ModelFiles(new File(dir, "a"), hub); check(!m.complete(), "a shortened file is noticed"); m.download(m.list()); check(m.complete(), "and repaired");
        ModelFiles c = new ModelFiles(new File(dir, "b"), hub); List<ModelFiles.Entry> cl = c.list(); c.cancel(); boolean threw = false; try { c.download(cl); } catch (java.io.IOException e) { threw = true; } check(threw && !c.complete(), "a cancelled download is not complete");
        for (String bad : new String[] { "onecall/../../x", "onecall//x" }) { evil = bad; threw = false; try { new ModelFiles(new File(dir, "c"), hub).list(); } catch (java.io.IOException e) { threw = e.getMessage().startsWith("unsafe"); } check(threw && !new File(dir, "c/files.json").exists(), "refused: " + bad); }
        System.out.println("all passed"); System.exit(0);
    }
}
