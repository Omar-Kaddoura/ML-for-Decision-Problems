package Algorithms;

public class FastMapEmbedding {
    private final int numberOfNodes;
    private int distantObject1;
    private int distantObject2;
    private double[][] embeddingCoordinates;
    private final double[][] euclideanDistances;
    private final int targetDimension;
    private int column;
    private final boolean verbose;

    public FastMapEmbedding(int targetDimension, int numberOfNodes, double[][] euclideanDistances, boolean verbose) {
        this.targetDimension = targetDimension;
        this.numberOfNodes = numberOfNodes;
        this.euclideanDistances = euclideanDistances;
        this.verbose = verbose;
    }

    public void embed() {
        embeddingCoordinates = new double[numberOfNodes][targetDimension];
        column = -1;
        System.out.println("Embedding Euclidean Distances:");

        FastMap(targetDimension, euclideanDistances);

        System.out.println("Embedding Finished.");
    }

    public double[][] getEmbeddingCoordinates() {
        return this.embeddingCoordinates;
    }

    private void FastMap(int targetDimension, double[][] euclideanDistances) {
        if (targetDimension <= 0)
            return;
        else
            column++;
        chooseDistantObjects(euclideanDistances);

        if (euclideanDistances[distantObject1][distantObject2] == 0) {
            for (int i = 0; i < numberOfNodes; i++)
                embeddingCoordinates[i][column] = 0;
            return;
        }
        for (int i = 0; i < numberOfNodes; i++) {
            double x = (Math.pow(euclideanDistances[distantObject1][i], 2) + Math.pow(euclideanDistances[distantObject1][distantObject2], 2) - Math.pow(euclideanDistances[distantObject2][i], 2)) / (2 * euclideanDistances[distantObject1][distantObject2]);
            embeddingCoordinates[i][column] = x;
        }
        double[][] euclideanDistancesPrime = new double[numberOfNodes][numberOfNodes];
        for (int i = 0; i < numberOfNodes; i++) {
            for (int j = i + 1; j < numberOfNodes; j++) {
                euclideanDistancesPrime[i][j] = Math.sqrt(Math.abs(Math.pow(euclideanDistances[i][j], 2) - Math.pow(embeddingCoordinates[i][column] - embeddingCoordinates[j][column], 2)));
                euclideanDistancesPrime[j][i] = euclideanDistancesPrime[i][j];
            }
        }
        FastMap(targetDimension - 1, euclideanDistancesPrime);
    }

    private void chooseDistantObjects(double[][] euclideanDistances) {
        int secondO = (int) (Math.random() * numberOfNodes);
        int firstO = -1;
        for (int c = 0; c < 5; c++) {
            double max = Integer.MIN_VALUE;
            firstO = -1;
            for (int i = 0; i < numberOfNodes; i++)
                if (max < euclideanDistances[secondO][i]) {
                    max = euclideanDistances[secondO][i];
                    firstO = i;
                }
            max = Integer.MIN_VALUE;
            for (int i = 0; i < numberOfNodes; i++) {
                if (max < euclideanDistances[firstO][i]) {
                    max = euclideanDistances[firstO][i];
                    secondO = i;
                }
            }
        }
        distantObject1 = firstO;
        distantObject2 = secondO;
        if (verbose) {
            System.out.println("Choosing Distant Objects:");
            System.out.println("Pivotal points are: " + (distantObject1) + " -- " + (distantObject2));
        }
    }
}
