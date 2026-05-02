#include <string>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>

#include "../Utils.h"

void task9_trajectories(double D_hat, double alpha) {
    std::vector<double> taus = {1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0};    

    const double max_force = 1.0 / alpha;  // max |dU/dx|
    const double dt_hat_max = alpha / (max_force + 4 * std::sqrt(2 * D_hat));
    const double dt_hat = 0.1 * dt_hat_max;  // Safety factor 0.1

    double t_max_hat = 500.0;

    for (double tau_hat : taus) {
        RatchetSimulator sim(42, alpha, D_hat, tau_hat);
        auto traj = sim.simulate(t_max_hat, dt_hat, false);  // flashing ON

        std::ofstream file("task9_traj_tau" + std::to_string(tau_hat) + ".dat");
        for (size_t i = 0; i < traj.size(); i += 100) {
            file << i * dt_hat << " " << traj[i] << "\n";
        }
    }
}

void task9_velocity(double D_hat, double alpha) {
    const double max_force = 1.0 / alpha;
    const double dt_hat_max = alpha / (max_force + 4 * std::sqrt(2 * D_hat));
    const double dt_hat = 0.1 * dt_hat_max;
    double t_max_hat = 20000.0;
    int n_particles = 200;

    // Physical conversion constants
    const double r1 = 12e-9;
    const double L = 20e-6;
    const double eta = 1e-3;
    const double Delta_U = 80.0 * 1.602176634e-19;
    const double gamma = 6 * M_PI * eta * r1;
    const double omega = Delta_U / (gamma * L * L);

    std::ofstream file("task9_velocity.dat");
    file << "# tau_hat tau_phys(s) v_hat v_phys(um/s) v_std_phys(um/s)\n";

    for (double log_tau = 0; log_tau <= 5.0; log_tau += 0.05) {
        double tau_hat = std::pow(10.0, log_tau);
        double v_sum = 0.0;
        double v_sum_sq = 0.0;

        for (int p = 0; p < n_particles; p++) {
            RatchetSimulator sim(p, alpha, D_hat, tau_hat);
            auto traj = sim.simulate(t_max_hat, dt_hat, false);
            double v = (traj.back() - traj.front()) / t_max_hat;
            v_sum += v;
            v_sum_sq += v * v;
        }

        double v_avg = v_sum / n_particles;
        double v_var = v_sum_sq / n_particles - v_avg * v_avg;
        double v_std = std::sqrt(v_var);

        // Convert to physical units
        double tau_phys = tau_hat / omega;
        double v_phys = v_avg * L * omega * 1e6;      // um/s
        double v_std_phys = v_std * L * omega * 1e6;   // um/s

        file << tau_hat << " " << tau_phys << " " << v_avg << " " 
             << v_phys << " " << v_std_phys << "\n";
        std::cout << "tau=" << tau_phys << "s  v=" << v_phys 
                  << " +/- " << v_std_phys << " um/s\n";
    }
}

int main() {
    const double alpha = 0.2;
    const double kBT = 26e-3 * 1.602176634e-19;
    const double Delta_U = 80.0 * 1.602176634e-19;
    const double D_hat = kBT / Delta_U;

    std::cout << "D_hat = " << D_hat << "\n";

    task9_trajectories(D_hat, alpha);
    task9_velocity(D_hat, alpha);
    return 0;
}