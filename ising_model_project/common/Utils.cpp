#include "common/Utils.hpp"

#include <cassert>
#include <fstream>
#include <iostream>
#include <random>

// constants
double k_B = 1.0;
double J = 1.0;
double mu = 1.0;

double computeEnergyOfLattice(std::vector<std::vector<int>>& lattice)
{
    assert(lattice.size() > 0);
    assert(lattice.size() == lattice[0].size());

    int L = static_cast<int>(lattice.size());
    double E = 0.0;

    double nearestNeighbourSum = 0.0;

    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) {
            nearestNeighbourSum = 0.0;

            // left neighbour
            nearestNeighbourSum += lattice[(i-1 +L) % L][j];

            // right neighbour
            nearestNeighbourSum += lattice[(i+1 +L) % L][j];

            // top neighbour 
            nearestNeighbourSum += lattice[i][(j-1 +L) % L];

            // bottom neighbour
            nearestNeighbourSum += lattice[i][(j+1 +L) % L];

            // update total energy
            nearestNeighbourSum *= lattice[i][j];
            E += nearestNeighbourSum;
        }
    }

    E *= -J / 2.0; // each pair counted twice
    return E;
}

double computeDeltaE(std::vector<std::vector<int>>& lattice, int i, int j)
{
    assert(lattice.size() > 0);
    assert(lattice.size() == lattice[0].size());

    int L = static_cast<int>(lattice.size());

    // Flipping spin s -> -s changes energy by 2*J*s*(sum of neighbors)
    // because each neighbor interaction changes from -J*s*s_n to -J*(-s)*s_n

    int spin = lattice[i][j];
    int neighbourSum = lattice[(i-1 +L) % L][j] + 
                    lattice[(i+1 +L) % L][j] + 
                    lattice[i][(j-1 +L) % L] + 
                    lattice[i][(j+1 +L) % L];

    double deltaE = 2.0 * J * spin * neighbourSum;
    return deltaE;
}

double computeProbabilityOfState(std::vector<std::vector<int>>& lattice, double T)
{
    double beta = 1.0 / (k_B * T);
    double E = computeEnergyOfLattice(lattice);
    double P = std::exp(-beta * E);
    return P;
}

std::vector<std::vector<int>> createRandomLattice(size_t L, uint32_t seed) {
    std::mt19937 gen(seed);
    std::vector<std::vector<int>> lattice(L, std::vector<int>(L));
    std::uniform_int_distribution<> dist(0, 1);
    
    for (size_t i = 0; i < L; ++i) {
        for (size_t j = 0; j < L; ++j) {
            lattice[i][j] = dist(gen) * 2 - 1;
        }
    }
    
    return lattice;
}

std::vector<std::vector<bool>> createFrozenMask(size_t L, double p, uint32_t seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<> dist(0, 1);
    std::vector<std::vector<bool>> frozenMask(L, std::vector<bool>(L, false));

    for (size_t i = 0; i < L; ++i) {
        for (size_t j = 0; j < L; ++j) {
            frozenMask[i][j] = (dist(gen) < p) ? true : false;
        }
    }

    return frozenMask;
}

std::vector<Sample> runMetropolis(std::vector<std::vector<int>>& lattice, double T, int numSweeps, int equilibrationSweeps, uint32_t seed)
{
    assert(lattice.size() > 0 && lattice[0].size() == lattice.size());
    int L = static_cast<int>(lattice.size());
    // std::cout << "Running Metropolis algorithm with L=" << L << ", T=" << T << ", numSweeps=" << numSweeps << ", equilibrationSweeps="  << equilibrationSweeps << std::endl;

    double beta = 1.0 / (k_B*T);
    std::vector<Sample> samples(numSweeps - equilibrationSweeps);

    std::mt19937 gen(seed);
    std::uniform_int_distribution<> posDist(0, L-1);
    std::uniform_real_distribution<> dist(0.0, 1.0);

    double curE = computeEnergyOfLattice(lattice);
    double curM = computeSum(lattice);

    for (size_t sweep = 0; sweep < numSweeps; ++sweep) {
        for (size_t step = 0; step < L*L; ++step) {
            int i = posDist(gen);
            int j = posDist(gen);
            double deltaE = computeDeltaE(lattice, i, j);

            if (deltaE <= 0.0) {
                // accept
                lattice[i][j] *= -1;

                // update energy & magnetization
                curE += deltaE;
                curM += lattice[i][j] * 2;
            } else {
                double r = dist(gen);
                double P_ratio = std::exp(-beta * deltaE);
                if (r <= P_ratio) {
                    // accept
                    lattice[i][j] *= -1;

                    // update energy & magnetization
                    curE += deltaE;
                    curM += lattice[i][j] * 2;
                }
            }
        }

        if (sweep >= equilibrationSweeps) {
            samples[sweep - equilibrationSweeps] = { curE, curM };
        }
    }

    return samples;
}

void metropolisSweep(std::vector<std::vector<int>>& lattice, double T, 
                     std::mt19937& gen, double& curE, double& curM) 
{
    int L = static_cast<int>(lattice.size());
    double beta = 1.0 / (k_B * T);
    std::uniform_int_distribution<> posDist(0, L - 1);
    std::uniform_real_distribution<> dist(0.0, 1.0);
    
    for (size_t step = 0; step < L * L; ++step) {
        int i = posDist(gen);
        int j = posDist(gen);
        double deltaE = computeDeltaE(lattice, i, j);
        
        if (deltaE <= 0.0 || dist(gen) <= std::exp(-beta * deltaE)) {
            lattice[i][j] *= -1;
            curE += deltaE;
            curM += lattice[i][j] * 2;
        }
    }
}

std::vector<Sample> runMetropolisWithImpurity(std::vector<std::vector<int>>& lattice, std::vector<std::vector<bool>>& frozenMask, double T, int numSweeps, int equilibrationSweeps, uint32_t seed)
{
    assert(lattice.size() > 0 && lattice[0].size() == lattice.size());
    assert(frozenMask.size() > 0 && frozenMask[0].size() == frozenMask.size());
    assert(lattice.size() == frozenMask.size() && lattice[0].size() == frozenMask[0].size());

    int L = static_cast<int>(lattice.size());
    // std::cout << "Running Metropolis algorithm with Impurity with L=" << L << ", T=" << T << ", numSweeps=" << numSweeps << ", equilibrationSweeps="  << equilibrationSweeps << std::endl;

    double beta = 1.0 / (k_B*T);
    std::vector<Sample> samples(numSweeps - equilibrationSweeps);

    std::mt19937 gen(seed);
    std::uniform_int_distribution<> posDist(0, L-1);
    std::uniform_real_distribution<> dist(0.0, 1.0);

    double curE = computeEnergyOfLattice(lattice);
    double curM = computeSum(lattice);

    for (size_t sweep = 0; sweep < numSweeps; ++sweep) {
        for (size_t step = 0; step < L*L; ++step) {
            int i = posDist(gen);
            int j = posDist(gen);
            double deltaE = computeDeltaE(lattice, i, j);

            if (deltaE <= 0.0) {
                // accept
                if (frozenMask[i][j]) {
                    continue;
                }
                lattice[i][j] *= -1;

                // update energy & magnetization
                curE += deltaE;
                curM += lattice[i][j] * 2;
            } else {
                double r = dist(gen);
                double P_ratio = std::exp(-beta * deltaE);
                if (r <= P_ratio) {
                    // accept
                    if (frozenMask[i][j]) {
                        continue;
                    }
                    lattice[i][j] *= -1;

                    // update energy & magnetization
                    curE += deltaE;
                    curM += lattice[i][j] * 2;
                }
            }
        }

        if (sweep >= equilibrationSweeps) {
            samples[sweep - equilibrationSweeps] = { curE, curM };
        }
    }

    return samples;
}

void metropolisSweepWithImpurity(std::vector<std::vector<int>>& lattice,
                                  const std::vector<std::vector<bool>>& frozenMask,
                                  double T, std::mt19937& gen, 
                                  double& curE, double& curM) 
{
    int L = static_cast<int>(lattice.size());
    double beta = 1.0 / (k_B * T);
    std::uniform_int_distribution<> posDist(0, L - 1);
    std::uniform_real_distribution<> dist(0.0, 1.0);
    
    for (size_t step = 0; step < L * L; ++step) {
        int i = posDist(gen);
        int j = posDist(gen);
        
        // Skip frozen sites
        if (frozenMask[i][j]) continue;
        
        double deltaE = computeDeltaE(lattice, i, j);
        
        if (deltaE <= 0.0 || dist(gen) <= std::exp(-beta * deltaE)) {
            lattice[i][j] *= -1;
            curE += deltaE;
            curM += lattice[i][j] * 2;
        }
    }
}

double computeSpecificHeatPerSpin(std::vector<Sample>& samples, double T, int N)
{
    double sum1 = 0.0;
    double sum2 = 0.0;
    int count = 0;
    for (Sample& s : samples) {
        sum1 += s.E;
        sum2 += s.E * s.E;
        ++count;
    }
    double meanOfE = sum1 / count;
    double meanOfESquared = sum2 / count;
    double variance = meanOfESquared - meanOfE * meanOfE;

    double C = variance / (k_B * T * T * N);
    return C;
}

double computeAverageEnergyPerSpin(std::vector<Sample>& samples, int N)
{
    double E = 0.0;
    for (Sample& s : samples) {
        E += s.E;
    }
    return E / (samples.size() * N);
}

double computeAbsAverageMagnetizationPerSpin(std::vector<Sample>& samples, int N)
{
    double M = 0.0;
    for (Sample& s : samples) {
        M += s.M;
    }
    double average = M / samples.size(); // gives average total magnetization
    return std::abs(average) / N; // per spin
}

void writeSnapshotToCSV(const std::string& filename,
                        const std::vector<std::vector<int>>& lattice)
{
    std::ofstream file(filename);
    for (size_t i = 0; i < lattice.size(); ++i) {
        for (size_t j = 0; j < lattice[i].size(); ++j) {
            if (j > 0) file << ",";
            file << lattice[i][j];
        }
        file << "\n";
    }
    file.close();
}

void writeSamplesToCSV(const std::string& filename, const std::vector<Sample>& samples)
{
    std::ofstream file(filename);
    file << "E,M\n";
    for (const auto& s : samples) {
        file << s.E << "," << s.M << "\n";
    }
    file.close();
}

std::vector<Sample> runMetropolisWithExtH(std::vector<std::vector<int>>& lattice, double T, double H, int numSweeps, int equilibrationSweeps, uint32_t seed)
{
    assert(lattice.size() > 0 && lattice[0].size() == lattice.size());
    int L = static_cast<int>(lattice.size());
    // std::cout << "Running Metropolis algorithm with L=" << L << ", T=" << T << ", H=" << H << ", numSweeps=" << numSweeps << ", equilibrationSweeps="  << equilibrationSweeps << std::endl;

    double beta = 1.0 / (k_B*T);
    std::vector<Sample> samples(numSweeps - equilibrationSweeps);

    std::mt19937 gen(seed);
    std::uniform_int_distribution<> posDist(0, L-1);
    std::uniform_real_distribution<> dist(0.0, 1.0);

    double curE = computeEnergyOfLattice(lattice) - H * computeSum(lattice);
    double curM = computeSum(lattice);

    for (size_t sweep = 0; sweep < numSweeps; ++sweep) {
        for (size_t step = 0; step < L*L; ++step) {
            int i = posDist(gen);
            int j = posDist(gen);
            double deltaE = computeDeltaE(lattice, i, j) + 2.0 * H * lattice[i][j];

            if (deltaE <= 0.0) {
                // accept
                lattice[i][j] *= -1;

                // update energy & magnetization
                curE += deltaE;
                curM += lattice[i][j] * 2;
            } else {
                double r = dist(gen);
                double P_ratio = std::exp(-beta * deltaE);
                if (r <= P_ratio) {
                    // accept
                    lattice[i][j] *= -1;

                    // update energy & magnetization
                    curE += deltaE;
                    curM += lattice[i][j] * 2;
                }
            }
        }

        if (sweep >= equilibrationSweeps) {
            samples[sweep - equilibrationSweeps] = { curE, curM };
        }
    }

    return samples;
}