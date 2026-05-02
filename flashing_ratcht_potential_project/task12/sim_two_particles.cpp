#include <string>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <omp.h>
#include "../Utils.h"

int main() {
    const double L = 20e-6;
    const double alpha = 0.2;
    const double eta = 1e-3;
    const double kBT = 26e-3 * 1.602176634e-19;
    const double Delta_U = 80.0 * 1.602176634e-19;

    const double r1 = 12e-9;
    const double r2 = 3 * r1;
    std::vector<double> radii = {r1, r2};
    std::vector<std::string> labels = {"r1", "r2"};

    const double D_hat = kBT / Delta_U;
    const double max_force = 1.0 / alpha;
    const double dt_hat_max = alpha / (max_force + 4 * std::sqrt(2 * D_hat));
    const double dt_hat = 0.1 * dt_hat_max;

    const int N = 100000;

    // Use tau_op for r1 
    const double gamma1 = 6 * M_PI * eta * r1;
    const double omega1 = Delta_U / (gamma1 * L * L);
    const double tau_op_phys = 0.445;  // seconds 

    // Snapshot at these cycle counts
    std::vector<int> cycle_snapshots = {0, 5, 10, 15, 20, 50, 100};

    for (size_t ri = 0; ri < radii.size(); ri++) {
        double r = radii[ri];
        double gamma = 6 * M_PI * eta * r;
        double omega = Delta_U / (gamma * L * L);
        double tau_hat = omega * tau_op_phys;

        std::vector<std::vector<double>> positions(cycle_snapshots.size(), std::vector<double>(N));

        // Total time = max cycles * tau
        double t_max_hat = cycle_snapshots.back() * tau_hat;

        #pragma omp parallel for schedule(dynamic)
        for (int p = 0; p < N; p++) {
            RatchetSimulator sim(p + ri * N, alpha, D_hat, tau_hat);
            auto traj = sim.simulate(t_max_hat, dt_hat, false);

            for (size_t s = 0; s < cycle_snapshots.size(); s++) {
                double t_snap = cycle_snapshots[s] * tau_hat;
                int idx = static_cast<int>(t_snap / dt_hat);
                if (idx >= static_cast<int>(traj.size())) idx = traj.size() - 1;
                positions[s][p] = traj[idx] * L * 1e6;  // µm
            }
        }

        for (size_t s = 0; s < cycle_snapshots.size(); s++) {
            std::ofstream file("task12_flash_" + labels[ri] + "_c" + std::to_string(cycle_snapshots[s]) + ".dat");
            for (int p = 0; p < N; p++)
                file << positions[s][p] << "\n";
        }

        std::cout << labels[ri] << ": omega=" << omega << " tau_hat=" << tau_hat << "\n";
    }

    return 0;
}