#include <random>
#include <fstream>
#include <cmath>
#include <iostream>
#include <chrono>

#include "common/Utils.hpp"


uint32_t SEED = 734572;


int main()
{
    std::cout << "Running task 1 subtask 4" << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    size_t L = 40;
    std::vector<double> p = { 0.0, 0.02, 0.10, 0.25 };

    std::vector<double> temperatures;
    for (double T = 1.5; T <= 3.5; T += 0.005) {
    temperatures.push_back(T);
    }

    int numSweeps = 100000;
    int equilibrationSweeps = 10000;

    int totalWork = p.size() * temperatures.size();
    int completed = 0;

    std::ofstream outfile("../task1/subtask4/results.csv");
    outfile << "p,T,E,M,C" << std::endl;

    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (int i = 0; i < p.size(); ++i) {
        for (int j = 0; j < temperatures.size(); ++j) {
            std::vector<std::vector<bool>> frozen = createFrozenMask(L, p[i], SEED + i);
            std::vector<std::vector<int>> lattice = createRandomLattice(L, SEED + i * temperatures.size() + j + 1000);

            double T = temperatures[j]; 

            double beta = 1.0 / (k_B * T);
            std::vector<Sample> samples(numSweeps-equilibrationSweeps);

            std::mt19937 gen(SEED + i *temperatures.size() + j + 49248);
            std::uniform_int_distribution<> posDist(0, L-1);
            std::uniform_real_distribution<> dist(0.0, 1.0);

            // init 
            double curE = computeEnergyOfLattice(lattice);
            double curM = computeSum(lattice);

            for (size_t sweep = 0; sweep < numSweeps; ++sweep) {
                for (size_t step = 0; step < L*L; ++step) {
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

                if (sweep >= equilibrationSweeps) {
                    samples[sweep-equilibrationSweeps] = {curE, curM};
                }
            }

            // compute mean energy, mean absolute magnetization, and specific heat
            double sumE = 0.0;
            double sumE2 = 0.0;
            double sumAbsM = 0.0;
            int nSamples = numSweeps - equilibrationSweeps;

            for (int k = 0; k < nSamples; ++k) {
                sumE += samples[k].E;
                sumE2 += samples[k].E * samples[k].E;
                sumAbsM += std::abs(samples[k].M);
            }

            double E = sumE / nSamples;
            double M = sumAbsM / nSamples;
            double C = (sumE2 / nSamples - E * E) / (k_B * T * T);

            #pragma omp critical
            {
                outfile << p[i] << "," << T << "," << E/(L*L) << "," << M/(L*L) << "," << C/(L*L) << std::endl;
            }

            #pragma omp atomic
            completed++;

            #pragma omp critical
            {
                std::cout << "\rProgress: " << completed << "/" << totalWork << " (" << (100 * completed / totalWork) << "%)" << std::flush;
            }

        } 
    }

    std::cout << std::endl;
    outfile.close();    

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Elapsed: " << elapsed.count() / 60.0 << " min" << std::endl;

    return 0;
}