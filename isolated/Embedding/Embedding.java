import Algorithms.FastMapEmbedding;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Scanner;

public class Embedding {
    private static final double DISCONNECTED_DISTANCE = 1.0e9;

    public static void main(String[] args) throws IOException {
        Config config = Config.fromArgs(args);

        if (config.inputGraphPath == null) {
            printUsage();
            return;
        }

        GraphData graph = readGraph(config);
        if (config.verbose) {
            System.out.println("Loaded graph with " + graph.numberOfNodes + " nodes.");
        }

        double[][] shortestPathDistances = computeShortestPathDistances(graph, config.verbose);
        double[][] embeddingMatrix = embedToTargetDimension(
            graph.numberOfNodes,
            shortestPathDistances,
            config.targetDimension,
            config.verbose
        );

        double[] smallRadius = new double[graph.numberOfNodes];
        double[] largeRadius = new double[graph.numberOfNodes];
        calculateRadii(graph.numberOfNodes, graph.adjacencyMatrix, embeddingMatrix, smallRadius, largeRadius, config.targetDimension);

        writeEmbeddingCoordinates(
            config.outputPath,
            graph.numberOfNodes,
            config.targetDimension,
            embeddingMatrix,
            smallRadius,
            largeRadius
        );

        if (config.verbose) {
            System.out.println("Embedding written to " + config.outputPath);
        }
    }

    private static void printUsage() {
        System.out.println("Usage:");
        System.out.println("java Embedding --input <graph.txt> --output <embedding.txt> [--dimension 2] [--zero-indexed] [--directed] [--verbose]");
    }

    private static GraphData readGraph(Config config) throws IOException {
        File file = new File(config.inputGraphPath);
        try (Scanner scan = new Scanner(file)) {
            int numberOfNodes = scan.nextInt();
            int numberOfEdges = scan.nextInt();
            int[][] adjacencyMatrix = new int[numberOfNodes][numberOfNodes];
            List<List<Integer>> adjacencyList = new ArrayList<>(numberOfNodes);
            for (int i = 0; i < numberOfNodes; i++) {
                adjacencyList.add(new ArrayList<>());
            }

            for (int i = 0; i < numberOfEdges; i++) {
                int a = scan.nextInt() - config.zeroIndexCorrection;
                int b = scan.nextInt() - config.zeroIndexCorrection;
                adjacencyMatrix[a][b] = 1;
                adjacencyList.get(a).add(b);

                if (!config.directed) {
                    adjacencyMatrix[b][a] = 1;
                    adjacencyList.get(b).add(a);
                }
            }

            return new GraphData(numberOfNodes, adjacencyMatrix, adjacencyList);
        }
    }

    private static double[][] computeShortestPathDistances(GraphData graph, boolean verbose) {
        if (verbose) {
            System.out.println("Computing shortest-path distance matrix.");
        }
        double[][] distances = new double[graph.numberOfNodes][graph.numberOfNodes];

        for (int source = 0; source < graph.numberOfNodes; source++) {
            Arrays.fill(distances[source], DISCONNECTED_DISTANCE);
            distances[source][source] = 0.0;

            ArrayDeque<Integer> queue = new ArrayDeque<>();
            queue.add(source);

            while (!queue.isEmpty()) {
                int current = queue.removeFirst();
                for (int neighbor : graph.adjacencyList.get(current)) {
                    if (distances[source][neighbor] == DISCONNECTED_DISTANCE) {
                        distances[source][neighbor] = distances[source][current] + 1.0;
                        queue.addLast(neighbor);
                    }
                }
            }
        }

        return distances;
    }

    private static double[][] embedToTargetDimension(int numberOfNodes, double[][] distances, int k, boolean verbose) {
        if (verbose) {
            System.out.println("Running FastMap embedding.");
        }
        FastMapEmbedding embedding = new FastMapEmbedding(k, numberOfNodes, distances, false);
        embedding.embed();
        return embedding.getEmbeddingCoordinates();
    }

    private static void calculateRadii(
        int numberOfNodes,
        int[][] adjacencyMatrix,
        double[][] embedding,
        double[] smallRadius,
        double[] largeRadius,
        int dimension
    ) {
        for (int i = 0; i < numberOfNodes; i++) {
            NodeDistance[] distances = new NodeDistance[numberOfNodes - 1];
            int index = 0;
            for (int j = 0; j < numberOfNodes; j++) {
                if (i == j) {
                    continue;
                }
                distances[index++] = new NodeDistance(calculateEuclideanDistance(embedding, i, j, dimension), j);
            }
            Arrays.sort(distances);

            double farthestNeighbor = Double.NaN;
            double nearestNonNeighbor = Double.NaN;

            for (NodeDistance distance : distances) {
                if (adjacencyMatrix[i][distance.node] == 1) {
                    farthestNeighbor = distance.distance;
                } else if (Double.isNaN(nearestNonNeighbor)) {
                    nearestNonNeighbor = distance.distance;
                }
            }

            smallRadius[i] = farthestNeighbor;
            largeRadius[i] = nearestNonNeighbor;
        }
    }

    private static double calculateEuclideanDistance(double[][] embedding, int a, int b, int dimension) {
        double distance = 0.0;
        for (int i = 0; i < dimension; i++) {
            double diff = embedding[a][i] - embedding[b][i];
            distance += diff * diff;
        }
        return Math.sqrt(distance);
    }

    public static void writeEmbeddingCoordinates(
        String outputPath,
        int numberOfNodes,
        int dimension,
        double[][] embedding,
        double[] smallRadius,
        double[] largeRadius
    ) throws IOException {
        try (FileWriter coordinatesWriter = new FileWriter(outputPath);
             PrintWriter coordinatesOutput = new PrintWriter(coordinatesWriter)) {
            coordinatesOutput.println(numberOfNodes + " " + dimension);
            for (int i = 0; i < numberOfNodes; i++) {
                for (int j = 0; j < dimension; j++) {
                    coordinatesOutput.printf(Locale.US, "%.8f ", embedding[i][j]);
                }
                coordinatesOutput.printf(Locale.US, "%.8f %.8f%n", smallRadius[i], largeRadius[i]);
            }
        }
    }

    private static class GraphData {
        private final int numberOfNodes;
        private final int[][] adjacencyMatrix;
        private final List<List<Integer>> adjacencyList;

        private GraphData(int numberOfNodes, int[][] adjacencyMatrix, List<List<Integer>> adjacencyList) {
            this.numberOfNodes = numberOfNodes;
            this.adjacencyMatrix = adjacencyMatrix;
            this.adjacencyList = adjacencyList;
        }
    }

    private static class NodeDistance implements Comparable<NodeDistance> {
        private final double distance;
        private final int node;

        private NodeDistance(double distance, int node) {
            this.distance = distance;
            this.node = node;
        }

        @Override
        public int compareTo(NodeDistance other) {
            return Double.compare(this.distance, other.distance);
        }
    }

    private static class Config {
        private String inputGraphPath;
        private String outputPath = "compressed_coordinates.txt";
        private int zeroIndexCorrection = 1;
        private int targetDimension = 2;
        private boolean directed = false;
        private boolean verbose = false;

        private static Config fromArgs(String[] args) {
            Config config = new Config();
            for (int i = 0; i < args.length; i++) {
                switch (args[i]) {
                    case "--input":
                        config.inputGraphPath = args[++i];
                        break;
                    case "--output":
                        config.outputPath = args[++i];
                        break;
                    case "--dimension":
                        config.targetDimension = Integer.parseInt(args[++i]);
                        break;
                    case "--zero-indexed":
                        config.zeroIndexCorrection = 0;
                        break;
                    case "--directed":
                        config.directed = true;
                        break;
                    case "--verbose":
                        config.verbose = true;
                        break;
                    default:
                        throw new IllegalArgumentException("Unknown argument: " + args[i]);
                }
            }
            return config;
        }
    }
}
