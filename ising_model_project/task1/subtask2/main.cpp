#include <iostream>
#include <chrono>
#include <random>
#include <map>
#include <fstream>
#include <atomic>
#include <cmath>

#include "common/Utils.hpp"

uint32_t SEED = 7348572;


void writeResultsToCSV(const std::string& filename,
                       const std::vector<double>& temperatures,
                       const std::vector<double>& avgE,
                       const std::vector<double>& avgM)
{
    std::ofstream file(filename);
    file << "temperature,energy,magnetization\n";
    for (size_t i = 0; i < temperatures.size(); ++i) {
        file << temperatures[i] << "," << avgE[i] << "," << avgM[i] << "\n";
    }
    file.close();
}

int main() {
    std::cout << "Running task 1 subtask 2" << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    size_t L = 40;
    int numSweeps = 100000;
    int equilibrationSweeps = 10000;

    std::vector<double> temperatures;
    for (double T = 1.5; T <= 3.5; T += 0.005) {
        temperatures.push_back(T);
    }

    double snapshotTemperatures[] = {1.5, 2.0, 2.3, 2.5, 3.5};

    std::vector<double> avgE_list(temperatures.size());
    std::vector<double> avgM_list(temperatures.size());
    std::map<double, std::vector<std::vector<int>>> snapshots;
    for (const double& T : snapshotTemperatures) {
        snapshots[T] = {};
    }

    std::atomic<int> completed(0);
    int total = temperatures.size();

    #pragma omp parallel for schedule(dynamic)
    for (size_t t = 0; t < temperatures.size(); ++t) {
        double T = temperatures[t];

        std::mt19937 gen(SEED);
        std::uniform_int_distribution<> posDist(0, L-1);
        std::uniform_real_distribution<> dist(0.0, 1.0);

        std::vector<std::vector<int>> lattice = createRandomLattice(L, SEED + t);
        double beta = 1.0 / (k_B * T);

        std::vector<double> E(numSweeps - equilibrationSweeps);
        std::vector<double> M(numSweeps - equilibrationSweeps);

        double curE = computeEnergyOfLattice(lattice);

        for (size_t sweep = 0; sweep < numSweeps; ++sweep) {
            for (size_t step = 0; step < L*L; ++step) {
                size_t i = posDist(gen);
                size_t j = posDist(gen);
                double deltaE = computeDeltaE(lattice, i, j);

                if (deltaE <= 0.0) {
                    // accept
                    lattice[i][j] *= -1;
                } else {
                    double r = dist(gen);
                    double P_ratio = std::exp(-beta * deltaE);
                    if (r <= P_ratio) {
                        // accept
                        lattice[i][j] *= -1;
                    }
                }
            }

            if (sweep >= equilibrationSweeps) {
                E[sweep - equilibrationSweeps] = computeEnergyOfLattice(lattice);
                M[sweep - equilibrationSweeps] = std::abs(computeAverage(lattice)); // average magnetization per spin
            }
        }

        for (const double& snapT : snapshotTemperatures) {
            if (std::abs(T - snapT) < 0.01) {
                snapshots[snapT] = lattice;
            }
        }

        avgE_list[t] = computeAverage(E);
        avgM_list[t] = computeAverage(M);

        completed++;
        std::cout << "\rProgress: " << completed.load() << "/" << total << std::flush;
    }
    std::cout << std::endl;

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Elapsed: " << elapsed.count() / 60.0 << " min" << std::endl;

    writeResultsToCSV("../task1/subtask2/results.csv", temperatures, avgE_list, avgM_list);
    for (auto& [T, lattice] : snapshots) {
        writeSnapshotToCSV("../task1/subtask2/snapshot_T" + std::to_string(T) + ".csv", lattice);
    }
    
    return 0;
}