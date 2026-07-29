import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/**
 * Loads the ANN exported from Keras and reproduces its forward pass in Java.
 * CIS 6005 - BPM Prediction
 */
public class BpmModel {

    private final int numFeatures;
    private final double[] mean;    // StandardScaler means
    private final double[] scale;   // StandardScaler standard deviations
    private final List<Layer> layers = new ArrayList<>();

    private static class Layer {
        int in;
        int out;
        String activation;
        double[][] weights;  // [in][out]
        double[] bias;       // [out]
    }

    public BpmModel(String path) throws IOException {
        BufferedReader br = new BufferedReader(new FileReader(path));

        numFeatures = Integer.parseInt(br.readLine().trim());
        mean  = parseLine(br.readLine(), numFeatures);
        scale = parseLine(br.readLine(), numFeatures);

        int numLayers = Integer.parseInt(br.readLine().trim());

        for (int l = 0; l < numLayers; l++) {
            String[] header = br.readLine().trim().split("\\s+");
            Layer layer = new Layer();
            layer.in = Integer.parseInt(header[0]);
            layer.out = Integer.parseInt(header[1]);
            layer.activation = header[2];

            double[] flat = parseLine(br.readLine(), layer.in * layer.out);
            layer.weights = new double[layer.in][layer.out];
            for (int i = 0; i < layer.in; i++) {
                for (int j = 0; j < layer.out; j++) {
                    layer.weights[i][j] = flat[i * layer.out + j];
                }
            }
            layer.bias = parseLine(br.readLine(), layer.out);
            layers.add(layer);
        }
        br.close();
    }

    private static double[] parseLine(String line, int expected) {
        String[] parts = line.trim().split("\\s+");
        if (parts.length != expected) {
            throw new IllegalStateException(
                "Expected " + expected + " values but found " + parts.length);
        }
        double[] values = new double[expected];
        for (int i = 0; i < expected; i++) {
            values[i] = Double.parseDouble(parts[i]);
        }
        return values;
    }

    public int getNumFeatures() {
        return numFeatures;
    }

    public int getLayerCount() {
        return layers.size();
    }

    /** Scales the raw features, then runs them through every layer. */
    public double predict(double[] rawFeatures) {
        if (rawFeatures.length != numFeatures) {
            throw new IllegalArgumentException(
                "Expected " + numFeatures + " features, received " + rawFeatures.length);
        }

        // Step 1: standardise, exactly as sklearn's StandardScaler does
        double[] x = new double[numFeatures];
        for (int i = 0; i < numFeatures; i++) {
            x[i] = (rawFeatures[i] - mean[i]) / scale[i];
        }

        // Step 2: forward pass through each dense layer
        for (Layer layer : layers) {
            double[] y = new double[layer.out];
            for (int j = 0; j < layer.out; j++) {
                double sum = layer.bias[j];
                for (int i = 0; i < layer.in; i++) {
                    sum += x[i] * layer.weights[i][j];
                }
                y[j] = layer.activation.equals("relu") ? Math.max(0.0, sum) : sum;
            }
            x = y;
        }

        return x[0];
    }
}