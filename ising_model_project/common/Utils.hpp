// AI Disclaimer: AI was used to write the doxygen comments

#pragma once

#include <vector>
#include <cassert>
#include <random>


// constants
extern double k_B;
extern double J;
extern double mu;


// structs
struct Sample
{
    double E;
    double M;
};


/**
 * @brief Computes the total energy of an Ising model lattice.
 * 
 * @param lattice Square 2D lattice of spins (+1 or -1) with periodic boundary conditions.
 * @return Total energy of the lattice configuration.
 */
double computeEnergyOfLattice(std::vector<std::vector<int>>& lattice);

/**
 * @brief Computes the energy change from flipping a single spin.
 * 
 * @param lattice Square 2D lattice of spins (+1 or -1) with periodic boundary conditions.
 * @param i Row index of the spin to flip.
 * @param j Column index of the spin to flip.
 * @return Energy change ΔE if spin at (i,j) were flipped.
 */
double computeDeltaE(std::vector<std::vector<int>>& lattice, int i, int j);

/**
 * @brief Computes the unnormalized Boltzmann probability of a lattice state.
 * 
 * @param lattice Square 2D lattice of spins (+1 or -1).
 * @param T Temperature of the system.
 * @return Unnormalized probability P*(S) = exp(-βE).
 */
double computeProbabilityOfState(std::vector<std::vector<int>>& lattice, double T);

/**
 * @brief Computes the average of a 1D vector.
 * 
 * @tparam T Numeric type of elements.
 * @param vec Non-empty vector.
 * @return Average value of all elements.
 */
template<typename T>
double computeAverage(const std::vector<T>& vec)
{
    assert(vec.size() > 0);
    double sum = 0.0;
    for (const auto& val : vec) {
        sum += val;
    }
    return sum / vec.size();
}

/**
 * @brief Computes the average of all elements in a nested vector of any depth.
 * 
 * @tparam T Nested vector type (e.g., vector<vector<int>>).
 * @param vec Non-empty nested vector.
 * @return Average value of all elements.
 */
template<typename T>
double computeAverage(const std::vector<std::vector<T>>& vec)
{
    assert(vec.size() > 0);
    double sum = 0.0;
    size_t count = 0;
    for (const auto& inner : vec) {
        sum += computeAverage(inner) * inner.size();
        count += inner.size();
    }
    return sum / count;
}

/**
 * @brief Computes the sum of a 1D vector.
 * 
 * @tparam T Numeric type of elements.
 * @param vec Non-empty vector.
 * @return sum of all elements.
 */
template<typename T>
double computeSum(const std::vector<T>& vec)
{
    assert(vec.size() > 0);
    double sum = 0.0;
    for (const auto& val : vec) {
        sum += val;
    }
    return sum;
}

/**
 * @brief Computes the sum of all elements in a nested vector of any depth.
 * 
 * @tparam T Nested vector type (e.g., vector<vector<int>>).
 * @param vec Non-empty nested vector.
 * @return Sum of all elements.
 */
template<typename T>
double computeSum(const std::vector<std::vector<T>>& vec)
{
    assert(vec.size() > 0);
    double sum = 0.0;
    for (const auto& inner : vec) {
        sum += computeSum(inner);
    }
    return sum;
}

std::vector<std::vector<int>> createRandomLattice(size_t L, uint32_t seed);
std::vector<std::vector<bool>> createFrozenMask(size_t L, double p, uint32_t seed);

// TODO: add description
std::vector<Sample> runMetropolis(std::vector<std::vector<int>>& lattice, double T, int numSweeps, int equilibrationSweeps, uint32_t seed);

// TODO: add description
void metropolisSweep(std::vector<std::vector<int>>& lattice, double T, std::mt19937& gen, double& curE, double& curM);

// TODO: add description
std::vector<Sample> runMetropolisWithImpurity(std::vector<std::vector<int>>& lattice, std::vector<std::vector<bool>>& frozenMask, double T, int numSweeps, int equilibrationSweeps, uint32_t seed);

// TODO: add description
void metropolisSweepWithImpurity(std::vector<std::vector<int>>& lattice, const std::vector<std::vector<bool>>& frozenMask,
                                  double T, std::mt19937& gen, double& curE, double& curM); 

// TODO: add description
double computeSpecificHeatPerSpin(std::vector<Sample>& samples, double T, int N);

// TODO: add description
double computeAverageEnergyPerSpin(std::vector<Sample>& samples, int N);

// TODO: add description
double computeAbsAverageMagnetizationPerSpin(std::vector<Sample>& samples, int N);

// TODO: add description
void writeSnapshotToCSV(const std::string& filename, const std::vector<std::vector<int>>& lattice);

// TODO: add description
void writeSamplesToCSV(const std::string& filename, const std::vector<Sample>& samples);

// TODO: add description
std::vector<Sample> runMetropolisWithExtH(std::vector<std::vector<int>>& lattice, double T, double H, int numSweeps, int equilibrationSweeps, uint32_t seed);
