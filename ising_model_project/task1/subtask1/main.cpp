#include <iostream>
#include <random>
#include <chrono>
#include <fstream>

#include "common/Utils.hpp"

uint32_t SEED = 523765;


void writeResultsToCSV(const std::string& filename,
                       const std::vector<double>& temperatures,
                       const std::vector<std::vector<double>>& allMagnetizations)
{
    std::ofstream file(filename);
    // header: sweep, T=2.1, T=2.3, T=2.5, ...
    file << "sweep";
    for (double T : temperatures) {
        file << ",T=" << T;
    }
    file << "\n";
    // one row per sweep, one column per temperature
    size_t numSweeps = allMagnetizations[0].size();
    for (size_t i = 0; i < numSweeps; ++i) {
        file << i;
        for (size_t j = 0; j < temperatures.size(); ++j) {
            file << "," << allMagnetizations[j][i];
        }
        file << "\n";
    }
    file.close();
}

int main() 
{
    std::cout << "Running task 1 subtask 1" << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    size_t L = 40;
    int numSweeps = 100000;
    int equilibrationSweeps = 0;
    std::vector<double> temperatures = { 2.1, 2.3, 2.5 };
    std::vector<std::vector<double>> allMagnetizations(temperatures.size());

    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < temperatures.size(); ++i) {
        double T = temperatures[i];
        std::cout << "T=" << std::to_string(T) << std::endl;

        std::vector<std::vector<int>> lattice = createRandomLattice(L, SEED + i);
        std::vector<Sample> samples = runMetropolis(lattice, T, numSweeps, equilibrationSweeps, SEED + i + 1000);
        
        std::vector<double> magnetizations(samples.size());
        for (size_t j = 0; j < samples.size(); ++j) {
            magnetizations[j] = samples[j].M;
        }
        allMagnetizations[i] = magnetizations;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Elapsed: " << elapsed.count() / 60.0 << " min" << std::endl;
    writeResultsToCSV("../task1/subtask1/results.csv", temperatures, allMagnetizations);
    
    return 0;
}