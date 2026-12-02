package com.voiceguard.app;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/**
 * The app's two models on the device, through ONNX Runtime (files in assets/models/, copied there by
 * web/scripts/copy-model.mjs):
 *   e7a  WavLM-Base+ + CNN-BiLSTM-Att, the verdict model: one 4-s window (64000 samples) -> {logit}
 *   t1   the same network with a frame head: one window of 64400 samples -> {clip, frames[25]} (0.16-s frames)
 *
 *   load({model})          copies the model to app storage once and opens a session
 *   score({model, wav})    wav = base64 of little-endian float32 samples of one prepared window
 *
 * Preprocessing (decode, 16 kHz, windows, padding), calibration and labelling run in JavaScript
 * (web/src/local.js, web/src/pipeline.js); this class only runs the networks.
 */
@CapacitorPlugin(name = "E7a")
public class E7aPlugin extends Plugin {
    private static final Map<String, Integer> SAMPLES = new HashMap<>();
    static {
        SAMPLES.put("e7a", 64000);
        SAMPLES.put("t1", 64400);
    }

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Map<String, OrtSession> sessions = new HashMap<>();
    private OrtEnvironment env;

    private static String model(PluginCall call) {
        String m = call.getString("model", "e7a");
        if (!SAMPLES.containsKey(m)) throw new IllegalArgumentException("unknown model " + m);
        return m;
    }

    @PluginMethod
    public void load(PluginCall call) {
        worker.execute(() -> {
            try {
                session(model(call));
                JSObject ret = new JSObject();
                ret.put("threads", threads());
                call.resolve(ret);
            } catch (Throwable t) {
                call.reject("Could not load the model: " + t.getMessage());
            }
        });
    }

    @PluginMethod
    public void score(PluginCall call) {
        String b64 = call.getString("wav");
        if (b64 == null) {
            call.reject("wav missing");
            return;
        }
        worker.execute(() -> {
            try {
                String name = model(call);
                OrtSession s = session(name);
                int n = SAMPLES.get(name);
                byte[] raw = android.util.Base64.decode(b64, android.util.Base64.NO_WRAP);
                if (raw.length != n * 4) throw new IllegalArgumentException("expected " + n + " samples, got " + raw.length / 4);
                FloatBuffer fb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
                long t0 = System.nanoTime();
                JSObject ret = new JSObject();
                try (OnnxTensor in = OnnxTensor.createTensor(env, fb, new long[]{1, n});
                     OrtSession.Result out = s.run(Collections.singletonMap("wav", in))) {
                    if (name.equals("t1")) {
                        ret.put("clip", (double) ((float[]) out.get(0).getValue())[0]);
                        float[] fr = ((float[][]) out.get(1).getValue())[0];
                        JSArray arr = new JSArray();
                        for (float v : fr) arr.put((double) v);
                        ret.put("frames", arr);
                    } else {
                        ret.put("logit", (double) ((float[]) out.get(0).getValue())[0]);
                    }
                }
                ret.put("ms", (System.nanoTime() - t0) / 1e6);
                call.resolve(ret);
            } catch (Throwable t) {
                call.reject("Scoring failed: " + t.getMessage());
            }
        });
    }

    private static int threads() {
        return Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors()));
    }

    private synchronized OrtSession session(String name) throws Exception {
        OrtSession s = sessions.get(name);
        if (s != null) return s;
        String asset = "models/" + name + ".int8.onnx";
        File file = new File(getContext().getFilesDir(), name + ".int8.onnx");
        long assetLen;
        try (android.content.res.AssetFileDescriptor fd = getContext().getAssets().openFd(asset)) {
            assetLen = fd.getLength();       // assets are stored uncompressed (build.gradle noCompress 'onnx')
        }
        if (!file.exists() || file.length() != assetLen) {
            File tmp = new File(file.getPath() + ".part");
            try (InputStream in = getContext().getAssets().open(asset); OutputStream out = new FileOutputStream(tmp)) {
                byte[] buf = new byte[1 << 20];
                int r;
                while ((r = in.read(buf)) > 0) out.write(buf, 0, r);
            }
            if (!tmp.renameTo(file)) throw new IllegalStateException("could not store the model");
        }
        if (env == null) env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions so = new OrtSession.SessionOptions();
        so.setIntraOpNumThreads(threads());
        so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        s = env.createSession(file.getPath(), so);
        sessions.put(name, s);
        return s;
    }
}
