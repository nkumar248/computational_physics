#include <string>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <omp.h>
#include "../Utils.h"

int main() {
    const double r1 = 12e-9;
    const double r2 = 3 * r1;
    const double L = 20e-6;
    const double alpha = 0.2;
    const double eta = 1e-3;
    const double kBT = 26e-3 * 1.602176634e-19;
    const double Delta_U = 80.0 * 1.602176634e-19;

    const double gamma1 = 6 * M_PI * eta * r1;
    const double gamma2 = 6 * M_PI * eta * r2;
    const double omega1 = Delta_U / (gamma1 * L * L);
    const double omega2 = Delta_U / (gamma2 * L * L);
    const double D_hat = kBT / Delta_U;

    const double max_force = 1.0 / alpha;
    const double dt_hat_max = alpha / (max_force + 4 * std::sqrt(2 * D_hat));
    const double dt_hat = 0.1 * dt_hat_max;

    const int n_particles = 100;

    std::cout << "omega1 = " << omega1 << ", omega2 = " << omega2 << "\n";
    std::cout << "omega1/omega2 = " << omega1 / omega2 << "\n";

    // === Simulation for r2 ===
    std::vector<double> tau_values;
    for (double log_tau = 0; log_tau <= 5.0; log_tau += 0.1)
        tau_values.push_back(std::pow(10.0, log_tau));

    int total = tau_values.size();
    int done = 0;
    std::vector<double> v_avgs(total), v_stds(total);

    double t_max_hat = 20000.0;

    #pragma omp parallel for schedule(dynamic)
    for (int ti = 0; ti < total; ti++) {
        double tau_hat = tau_values[ti];  // same reduced tau as r1 scan

        double vs = 0.0, vs2 = 0.0;
        for (int p = 0; p < n_particles; p++) {
            RatchetSimulator sim(p + ti * n_particles, alpha, D_hat, tau_hat);
            auto traj = sim.simulate(t_max_hat, dt_hat, false);
            double v = (traj.back() - traj.front()) / t_max_hat;
            vs += v;
            vs2 += v * v;
        }
        v_avgs[ti] = vs / n_particles;
        v_stds[ti] = std::sqrt(vs2 / n_particles - v_avgs[ti] * v_avgs[ti]);

        #pragma omp critical
        {
            done++;
            std::cout << "\r[" << done << "/" << total << "]" << std::flush;
        }
    }
    std::cout << "\n";

    // Write: tau_hat, tau_phys_r2, v_hat, v_phys_r2
    std::ofstream file("task11_velocity_r2.dat");
    file << "# tau_hat tau_phys_r2(s) v_hat v_phys_r2(um/s) v_std_phys(um/s)\n";
    for (int ti = 0; ti < total; ti++) {
        double tau_phys = tau_values[ti] / omega2;
        double v_phys = v_avgs[ti] * L * omega2 * 1e6;
        double v_std_phys = v_stds[ti] * L * omega2 * 1e6;
        file << tau_values[ti] << " " << tau_phys << " "
             << v_avgs[ti] << " " << v_phys << " " << v_std_phys << "\n";
    }

    return 0;
}