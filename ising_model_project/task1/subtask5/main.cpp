#include <random>
#include <fstream>
#include <cmath>
#include <iostream>
#include <chrono>

#include "common/Utils.hpp"


uint32_t SEED = 94872902;


int main()
{
    std::cout << "Running task 1 subtask 5" << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    size_t L = 100;
    std::vector<double> p = { 0.02, 0.10, 0.25 };
    int numRuns = 3;

    double T_start = 4.0;
    double coolingFactor = 0.995;
    double T_end = 0.001;

    int sweepsPerTemp = 500;

    std::ofstream outfile("../task1/subtask5/results.csv");
    outfile << "p,run,E,M" << std::endl;

    for (int i = 0; i < p.size(); ++i) {
        for (int run = 0; run < numRuns; ++run) {
            std::vector<std::vector<bool>> frozen = createFrozenMask(L, p[i], SEED + i);
            std::vector<std::vector<int>> lattice = createRandomLattice(L, SEED + i * p.size() + run);

            std::mt19937 gen(SEED + i * p.size() + run + 49248);
            std::uniform_int_distribution<> posDist(0, L-1);
            std::uniform_real_distribution<> dist(0.0, 1.0);

            double curE = computeEnergyOfLattice(lattice);
            double curM = computeSum(lattice);

            for (double T = T_start; T > T_end; T *= coolingFactor) {
                double beta = 1.0 / (k_B * T);

                for (int sweep = 0; sweep < sweepsPerTemp; ++sweep) {
                    for (int step = 0; step < L*L; ++step) {
                        int m = posDist(gen);
                        int n = posDist(gen);

                        if (frozen[m][n]) continue;

                        double deltaE = computeDeltaE(lattice, m, n);
                        if (deltaE <= 0.0 || dist(gen) <= std::exp(-beta * deltaE)) {
                            lattice[m][n] *= -1;
                            curE += deltaE;
                            curM += lattice[m][n] * 2;
                        }
                    }
                }
            }

            double finalE = curE / (L * L);
            double finalM = curM / (L * L);
            std::cout << "p=" << p[i] << " run=" << run << " E=" << finalE << " M=" << finalM << std::endl;
            outfile << p[i] << "," << run << "," << finalE << "," << finalM << std::endl;

            std::ofstream snap("../task1/subtask5/snapshot_p" + std::to_string(p[i]) + "_run" + std::to_string(run) + ".csv");
            for (int r = 0; r < L; ++r) {
                for (int c = 0; c < L; ++c) {
                    snap << lattice[r][c];
                    if (c < L - 1) snap << ",";
                }
                snap << "\n";
            }
            snap.close();

            std::ofstream fmask("../task1/subtask5/frozen_p" + std::to_string(p[i]) + ".csv");
            for (int r = 0; r < L; ++r) {
                for (int c = 0; c < L; ++c) {
                    fmask << frozen[r][c];
                    if (c < L - 1) fmask << ",";
                }
                fmask << "\n";
            }
            fmask.close();
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Elapsed: " << elapsed.count() / 60.0 << " min" << std::endl;
    return 0;
}