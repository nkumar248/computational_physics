#include <iostream>
#include <chrono>
#include <random>
#include <map>
#include <fstream>

#include "common/Utils.hpp"


uint32_t SEED = 3748273;


void writeResultsToCSV(const std::string& filename,
                       const std::vector<int>& latticeSizes,
                       const std::vector<double>& temperatures,
                       const std::map<int, std::vector<double>>& results)
{
    std::ofstream file(filename);
    // header
    file << "T";
    for (int L : latticeSizes) {
        file << ",C_L" << L;
    }
    file << "\n";
    // data
    for (size_t i = 0; i < temperatures.size(); ++i) {
        file << temperatures[i];
        for (int L : latticeSizes) {
            file << "," << results.at(L)[i];
        }
        file << "\n";
    }
    file.close();
}

std::vector<double> computeSpecificHeatPerSpin(int latticeSize, const std::vector<double>& temperatures, int numSweeps, int equilibrationSweeps, uint32_t seed)
{
    int N = latticeSize * latticeSize;
    std::vector<double> specificHeat(temperatures.size());

    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < temperatures.size(); ++i) {
        double T = temperatures[i];

        std::vector<std::vector<int>> lattice = createRandomLattice(latticeSize, seed + i); // change seed for every temperature
        std::vector<Sample> samples = runMetropolis(lattice, T, numSweeps, equilibrationSweeps, seed + i + 1000); // change seed for every temperature (with offset from random lattice creation)

        // compute variance
        double sum1 = 0.0;
        double sum2 = 0.0;
        int count = 0;
        for (Sample& s : samples) {
            sum1 += s.E;
            sum2 += s.E * s.E;
            ++count;
        }
        double mean = sum1 / count;
        double meanOfSquares = sum2 / count;

        double variance = meanOfSquares - mean * mean;

        // compute C
        // double C = variance / (k_B * T * T * N);
        double C = variance / (T * T * N);
        specificHeat[i] = C;
    }

    return specificHeat;
}

int main() 
{
    std::cout << "Running task 1 subtask 3" << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    std::vector<int> latticeSizes = { 10, 15, 20, 25, 30, 35, 40 };

    std::vector<double> temperatures;
    for (double T = 1.5; T <= 3.5; T += 0.005) {
        temperatures.push_back(T);
    }

    int numSweeps = 100000;
    int equilibrationSweeps = 10000;

    std::map<int, std::vector<double>> results;  

    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < latticeSizes.size(); ++i) {
        std::cout << "Computing specific heat for L=" << latticeSizes[i] << std::endl;
        #pragma omp critical
        {
            results[latticeSizes[i]] = computeSpecificHeatPerSpin(latticeSizes[i], temperatures, numSweeps, equilibrationSweeps, SEED * latticeSizes[i]); // offset seed a bit for each lattice size
        }
    }
    writeResultsToCSV("../task1/subtask3/specific_heat.csv", latticeSizes, temperatures, results);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Elapsed: " << elapsed.count() / 60.0 << " min" << std::endl;
    return 0;
}