#include <iostream>
#include <chrono>
#include <fstream>

#include "common/Utils.hpp"

uint32_t SEED = 351643;

void writeResultsToCSV(const std::string& filename, const std::vector<Sample>& samples) {
    std::ofstream file(filename);
    file << "sweep,E,M\n";
    for (size_t i = 0; i < samples.size(); ++i) {
        file << i << "," << samples[i].E << "," << samples[i].M << "\n";
    }
    file.close();
}

int main() {
    std::cout << "Running Task 2 Subtask 1" << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    size_t L = 40;
    int numSweeps = 100000;
    int equilibrationSweeps = 0;

    double T = 2.3; // just above the Tc
    double H = 0.01;

    std::vector<std::vector<int>> lattice = createRandomLattice(L, SEED);
    std::vector<Sample> samples = runMetropolisWithExtH(lattice, T, H, numSweeps, equilibrationSweeps, SEED + 1000);
    writeResultsToCSV("../task2/subtask1/magnetizations.csv", samples);

    // save some snapshots
    // technically doesnt correspond to magnetization plot exactly but physically correct, would have to adapt runMetropolis function to save snapshots
    lattice = createRandomLattice(L, SEED);
    samples = runMetropolisWithExtH(lattice, T, H, 1000, equilibrationSweeps, SEED + 1000);
    writeSnapshotToCSV("../task2/subtask1/snapshot1000sweeps.csv", lattice);
    samples = runMetropolisWithExtH(lattice, T, H, 9000, equilibrationSweeps, SEED + 23423);
    writeSnapshotToCSV("../task2/subtask1/snapshot10000sweeps.csv", lattice);
    samples = runMetropolisWithExtH(lattice, T, H, 20000, equilibrationSweeps, SEED + 4324);
    writeSnapshotToCSV("../task2/subtask1/snapshot30000sweeps.csv", lattice);
    samples = runMetropolisWithExtH(lattice, T, H, 20000, equilibrationSweeps, SEED + 909823);
    writeSnapshotToCSV("../task2/subtask1/snapshot50000sweeps.csv", lattice);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    std::cout << "Elapsed: " << elapsed.count() / 60.0 << " min" << std::endl;
    return 0;
}