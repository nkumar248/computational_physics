#include <iostream>
#include <cmath>
#include <vector>
#include <fstream>

#include "../Utils.h"

void test_gaussian_rng() {
    GaussianRNG rng(12345);

    const int N = 1000000;
    std::vector<double> samples(N);

    std::ofstream out("gaussian_samples.txt");

    for (int i = 0; i < N; i++) {
        samples[i] = rng.sample();
        out << samples[i] << "\n";
    }

    out.close();

    double mean = 0.0;
    for (double x : samples) mean += x;
    mean /= N;

    double variance = 0.0;
    for (double x : samples) {
        double diff = x - mean;
        variance += diff * diff;
    }
    variance /= N;

    double stddev = std::sqrt(variance);

    std::cout << "N = " << N << "\n";
    std::cout << "Mean: " << mean << " (expected: 0.0)\n";
    std::cout << "Std dev: " << stddev << " (expected: 1.0)\n";
    std::cout << "Variance: " << variance << " (expected: 1.0)\n";

    bool mean_ok = std::abs(mean) < 0.01;
    bool stddev_ok = std::abs(stddev - 1.0) < 0.01;

    std::cout << "\nTest " << (mean_ok && stddev_ok ? "PASSED" : "FAILED") << "\n";
    std::cout << "Samples written to gaussian_samples.txt\n";
}

int main() {
    test_gaussian_rng();
}