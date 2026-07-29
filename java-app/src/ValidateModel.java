import java.io.BufferedReader;
import java.io.FileReader;

/** Checks the Java forward pass against the recorded Keras output. */
public class ValidateModel {

    public static void main(String[] args) throws Exception {
        BpmModel model = new BpmModel("model.txt");
        System.out.println("Loaded model: " + model.getNumFeatures()
                           + " features, " + model.getLayerCount() + " dense layers");

        BufferedReader br = new BufferedReader(new FileReader("reference_test.txt"));
        String[] parts = br.readLine().trim().split("\\s+");
        double expected = Double.parseDouble(br.readLine().trim());
        br.close();

        double[] input = new double[parts.length];
        for (int i = 0; i < parts.length; i++) {
            input[i] = Double.parseDouble(parts[i]);
        }

        double actual = model.predict(input);
        double diff = Math.abs(actual - expected);

        System.out.println();
        System.out.printf("Expected (Keras) : %.6f%n", expected);
        System.out.printf("Actual   (Java)  : %.6f%n", actual);
        System.out.printf("Difference       : %.10f%n", diff);
        System.out.println();
        System.out.println(diff < 1e-3
            ? "PASS - the Java port reproduces the Keras model"
            : "FAIL - the implementations diverge, do not proceed");
    }
}