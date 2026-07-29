import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.HashMap;
import java.util.Map;

/**
 * Web server exposing the ported ANN as a BPM prediction service.
 * Uses only the JDK's built-in HTTP server - no external dependencies.
 * CIS 6005 - BPM Prediction
 */
public class BpmServer {

    private static final String[] FEATURES = {
        "RhythmScore", "AudioLoudness", "VocalContent", "AcousticQuality",
        "InstrumentalScore", "LivePerformanceLikelihood", "MoodScore",
        "TrackDurationMs", "Energy"
    };

    private static final int PORT = 8080;
    private static BpmModel model;

    public static void main(String[] args) throws Exception {
        model = new BpmModel("model.txt");
        System.out.println("Model loaded: " + model.getNumFeatures()
                           + " features, " + model.getLayerCount() + " dense layers");

        HttpServer server = HttpServer.create(new InetSocketAddress(PORT), 0);
        server.createContext("/", new PageHandler());
        server.createContext("/predict", new PredictHandler());
        server.setExecutor(null);
        server.start();

        System.out.println("Server running at http://localhost:" + PORT);
        System.out.println("Press Ctrl+C to stop.");
    }

    /** Serves the HTML front end. */
    static class PageHandler implements HttpHandler {
        public void handle(HttpExchange ex) throws IOException {
            String path = ex.getRequestURI().getPath();
            if (path.equals("/") || path.equals("/index.html")) {
                Path file = Paths.get("web", "index.html");
                if (!Files.exists(file)) {
                    send(ex, 500, "text/plain", "web/index.html not found".getBytes(StandardCharsets.UTF_8));
                    return;
                }
                send(ex, 200, "text/html; charset=utf-8", Files.readAllBytes(file));
            } else {
                send(ex, 404, "text/plain", "Not found".getBytes(StandardCharsets.UTF_8));
            }
        }
    }

    /** Accepts nine features and returns a predicted BPM as JSON. */
    static class PredictHandler implements HttpHandler {
        public void handle(HttpExchange ex) throws IOException {
            if (!ex.getRequestMethod().equalsIgnoreCase("POST")) {
                sendJson(ex, 405, "{\"error\":\"Use POST\"}");
                return;
            }

            String body;
            try (InputStream in = ex.getRequestBody()) {
                body = new String(in.readAllBytes(), StandardCharsets.UTF_8);
            }

            Map<String, String> form = parseForm(body);
            double[] input = new double[FEATURES.length];

            for (int i = 0; i < FEATURES.length; i++) {
                String raw = form.get(FEATURES[i]);
                if (raw == null || raw.trim().isEmpty()) {
                    sendJson(ex, 400, "{\"error\":\"Missing value for " + FEATURES[i] + "\"}");
                    return;
                }
                try {
                    input[i] = Double.parseDouble(raw.trim());
                } catch (NumberFormatException e) {
                    sendJson(ex, 400, "{\"error\":\"" + FEATURES[i] + " is not a valid number\"}");
                    return;
                }
            }

            long t0 = System.nanoTime();
            double bpm = model.predict(input);
            double ms = (System.nanoTime() - t0) / 1_000_000.0;

            String json = String.format("{\"bpm\":%.4f,\"inferenceMs\":%.4f}", bpm, ms);
            System.out.printf("Prediction: %.4f BPM (%.3f ms)%n", bpm, ms);
            sendJson(ex, 200, json);
        }
    }

    private static Map<String, String> parseForm(String body) {
        Map<String, String> map = new HashMap<>();
        if (body == null || body.isEmpty()) return map;
        for (String pair : body.split("&")) {
            int eq = pair.indexOf('=');
            if (eq > 0) {
                String k = URLDecoder.decode(pair.substring(0, eq), StandardCharsets.UTF_8);
                String v = URLDecoder.decode(pair.substring(eq + 1), StandardCharsets.UTF_8);
                map.put(k, v);
            }
        }
        return map;
    }

    private static void sendJson(HttpExchange ex, int code, String json) throws IOException {
        send(ex, code, "application/json; charset=utf-8", json.getBytes(StandardCharsets.UTF_8));
    }

    private static void send(HttpExchange ex, int code, String contentType, byte[] body) throws IOException {
        ex.getResponseHeaders().set("Content-Type", contentType);
        ex.sendResponseHeaders(code, body.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(body);
        }
    }
}