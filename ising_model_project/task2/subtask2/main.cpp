#include <iostream>
#include <map>
#include <fstream>
#include <atomic>

#include "common/Utils.hpp"

uint32_t SEED = 452358;


void writeChiResultsToCSV(const std::string& filename, const std::vector<double>& H,
                          const std::vector<double>& temperatures,
                          const std::vector<std::vector<double>>& M,
                          const std::vector<std::vector<double>>& chi) {
    std::ofstream file(filename);
    file << "H,T,M,chi\n";
    for (size_t i = 0; i < H.size(); ++i) {
        for (size_t j = 0; j < temperatures.size(); ++j) {
            file << H[i] << "," << temperatures[j] << "," << M[i][j] << "," << chi[i][j] << "\n";
        }
    }
    file.close();
}

int main() {
    std::cout << "Running Task 2 Subtask 2" << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    size_t L = 40;
    std::vector<double> H = { 0.01, 0.02, 0.03, 0.04, 0.05 };

    int numSweeps = 50000;
    int equilibrationSweeps = 10000;

    std::vector<double> temperatures;
    // for (double T = 1.5; T < 2.0; T += 0.1) {
    //     temperatures.push_back(T);
    // }
    // for (double T = 2.0; T <= 2.5; T += 0.01) {
    //     temperatures.push_back(T);
    // }
    // for (double T = 2.6; T <= 3.5; T += 0.1) {
    //     temperatures.push_back(T);
    // }
    for (double T = 1.5; T <= 3.5; T += 0.005) {
        temperatures.push_back(T);
    }

    std::vector<std::vector<double>> M_results(H.size(), std::vector<double>(temperatures.size()));
    std::vector<std::vector<double>> chi_results(H.size(), std::vector<double>(temperatures.size()));


    std::atomic<int> progress(0);
    auto startOmp = std::chrono::steady_clock::now();
    int total = H.size() * temperatures.size();

    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (size_t i = 0; i < H.size(); ++i) {
        for (size_t j = 0; j < temperatures.size(); ++j) {
            std::vector<std::vector<int>> lattice = createRandomLattice(L, SEED + i);
            std::vector<Sample> samples = runMetropolisWithExtH(lattice, temperatures[j], H[i], numSweeps, equilibrationSweeps, SEED + 1000 + i);

            // calculate M and chi
            double sum = 0.0;
            double sumOfSquares = 0.0;

            for (Sample& s : samples) {
                sum += s.M;
                sumOfSquares += s.M * s.M;
            }

            double mean = sum / samples.size();
            double meanOfSquares = sumOfSquares / samples.size();
            double variance = meanOfSquares - mean * mean;

            double M = sum / samples.size(); // average
            M = std::abs(M); // absolute value
            M /= L*L; // per spin

            double chi = variance / (k_B * temperatures[j]);

            M_results[i][j] = M;
            chi_results[i][j] = chi;

            int done = ++progress;
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - startOmp).count();
            double eta = elapsed / done * (total - done);
            int eta_min = (int)eta / 60;
            int eta_sec = (int)eta % 60;
            std::cout << "\r" << done << "/" << total
                    << " done | ETA: " << eta_min << "m " << eta_sec << "s   "
                    << std::flush;
        }
    }

    writeChiResultsToCSV("../task2/subtask2/chi_results_2.csv", H, temperatures, M_results, chi_results);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Elapsed: " << elapsed.count() / 60.0 << " min" << std::endl;
    return 0;
}