#include <string>
#include <iostream>
#include <fstream>

#include "../Utils.h"

void check_boltzmann(double D_hat, const std::string& prefix) {
    const double alpha = 0.2;
    const double tau_hat = 1.0; // unused

    // Time step criterion from Eq. 2.8
    const double max_force = 1.0 / alpha;  // max |dU/dx|
    const double dt_hat_max = alpha / (max_force + 4 * std::sqrt(2 * D_hat));
    const double dt_hat = 0.1 * dt_hat_max;  // Safety factor 0.1

    RatchetSimulator sim(42, alpha, D_hat, tau_hat);
    double t_max_hat = 10000.0;
    auto traj = sim.simulate(t_max_hat, dt_hat, true);

    // --- Trajectory x vs t ---
    {
        std::ofstream file(prefix + "_trajectory.dat");
        for (size_t i = 0; i < traj.size(); i += 100) { // subsample
            file << i * dt_hat << " " << traj[i] << "\n";
        }
    }

    // --- Position histogram p(x) vs Boltzmann ---
    {
        const int nbins = 100;
        std::vector<int> hist(nbins, 0);
        for (double x_hat : traj) {
            double x_mod = std::fmod(x_hat, 1.0);
            if (x_mod < 0.0) x_mod += 1.0;
            int bin = static_cast<int>(x_mod * nbins);
            if (bin >= nbins) bin = nbins - 1;
            hist[bin]++;
        }

        // Compute normalization for Boltzmann
        double Z = 0.0;
        double dx = 1.0 / nbins;
        for (int i = 0; i < nbins; i++) {
            double x = (i + 0.5) * dx;
            double U = (x < alpha) ? x / alpha : (1.0 - x) / (1.0 - alpha);
            Z += std::exp(-U / D_hat) * dx;
        }

        std::ofstream file(prefix + "_position.dat");
        double norm = traj.size() * dx;
        for (int i = 0; i < nbins; i++) {
            double x = (i + 0.5) * dx;
            double U = (x < alpha) ? x / alpha : (1.0 - x) / (1.0 - alpha);
            double p_obs = hist[i] / norm;
            double p_boltz = std::exp(-U / D_hat) / Z;
            file << x << " " << p_obs << " " << p_boltz << "\n";
        }
    }

    // --- Energy histogram p(U) vs eq 2.11 ---
    {
        const int nbins = 100;
        std::vector<int> hist(nbins, 0);
        for (double x_hat : traj) {
            double x_mod = std::fmod(x_hat, 1.0);
            if (x_mod < 0.0) x_mod += 1.0;
            double U = (x_mod < alpha) ? x_mod / alpha : (1.0 - x_mod) / (1.0 - alpha);
            int bin = static_cast<int>(U * nbins);
            if (bin >= nbins) bin = nbins - 1;
            hist[bin]++;
        }

        double dU = 1.0 / nbins;
        double norm = traj.size() * dU;
        double Z_energy = D_hat * (1.0 - std::exp(-1.0 / D_hat));

        std::ofstream file(prefix + "_energy.dat");
        for (int i = 0; i < nbins; i++) {
            double U = (i + 0.5) * dU;
            double p_obs = hist[i] / norm;
            double p_boltz = std::exp(-U / D_hat) / Z_energy;
            file << U << " " << p_obs << " " << p_boltz << "\n";
        }
    }

    std::cout << "D_hat = " << D_hat << ", dt_hat = " << dt_hat
              << ", steps = " << static_cast<int>(t_max_hat / dt_hat) << "\n";
}

int main() {
    check_boltzmann(10.0, "task7_DU0.1");   // Delta_U = 0.1 kBT  -> D_hat = kBT/DU = 10
    check_boltzmann(0.1, "task7_DU10");     // Delta_U = 10 kBT   -> D_hat = 0.1
    return 0;
}