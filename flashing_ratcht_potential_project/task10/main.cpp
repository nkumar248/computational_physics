#include <string>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <utility>
#include <omp.h>
#include "../Utils.h"

int main() {
    // Experimental parameters from [2] Fig. 3
    const double r1 = 12e-9;
    const double L = 2e-6;
    const double alpha = 0.2;
    const double eta = 1e-3;
    const double kBT = 26e-3 * 1.602176634e-19;
    const double Delta_U = 80.0 * 1.602176634e-19;

    const double gamma = 6 * M_PI * eta * r1;
    const double omega = Delta_U / (gamma * L * L);
    const double D_hat = kBT / Delta_U;

    const double max_force = 1.0 / alpha;
    const double dt_hat_max = alpha / (max_force + 4 * std::sqrt(2 * D_hat));
    const double dt_hat = 0.1 * dt_hat_max;

    const int n_particles = 200;

    std::cout << "D_hat = " << D_hat << "\n";
    std::cout << "omega = " << omega << "\n";
    std::cout << "dt_hat = " << dt_hat << "\n";

    // === Part 1: Trajectories at experimental tau ===
    const double tau_phys = 1.0 / 0.7;
    const double tau_hat = omega * tau_phys;
    const double t_max_phys = 20.0 * tau_phys;
    const double t_max_hat = omega * t_max_phys;

    std::cout << "tau_hat = " << tau_hat << "\n";
    std::cout << "\n--- Trajectories ---\n";

    const int n_traj = 5;
    std::vector<std::vector<std::pair<double, double>>> traj_data(n_traj);
    double v_sum = 0.0, v_sum_sq = 0.0;

    // All particles for velocity, but only save first n_traj trajectories
    std::vector<double> velocities(n_particles);

    #pragma omp parallel for schedule(dynamic)
    for (int p = 0; p < n_particles; p++) {
        RatchetSimulator sim(p, alpha, D_hat, tau_hat);
        auto traj = sim.simulate(t_max_hat, dt_hat, false);

        double displacement = (traj.back() - traj.front()) * L * 1e6;
        double time = t_max_phys;
        velocities[p] = displacement / time;

        if (p < n_traj) {
            for (size_t i = 0; i < traj.size(); i += 100) {
                double t_phys = i * dt_hat / omega;
                double x_phys = traj[i] * L * 1e6;
                traj_data[p].push_back({t_phys, x_phys});
            }
        }
    }

    // Compute stats
    for (int p = 0; p < n_particles; p++) {
        v_sum += velocities[p];
        v_sum_sq += velocities[p] * velocities[p];
    }
    double v_avg = v_sum / n_particles;
    double v_std = std::sqrt(v_sum_sq / n_particles - v_avg * v_avg);
    std::cout << "At experimental tau=" << tau_phys << "s: v = "
              << v_avg << " +/- " << v_std << " um/s\n";

    // Write trajectories
    std::ofstream traj_file("task10_trajectories.dat");
    for (int p = 0; p < n_traj; p++) {
        for (auto& [t, x] : traj_data[p])
            traj_file << p << " " << t << " " << x << "\n";
        traj_file << "\n";
    }

    // === Part 2: Velocity scan ===
    std::cout << "\n--- Velocity scan ---\n";

    std::vector<double> tau_values;
    for (double log_tau = -1.0; log_tau <= 2.0; log_tau += 0.1)
        tau_values.push_back(std::pow(10.0, log_tau));

    int total = tau_values.size();
    int done = 0;
    std::vector<double> v_avgs(total), v_stds(total);

    #pragma omp parallel for schedule(dynamic)
    for (int ti = 0; ti < total; ti++) {
        double tau_s = tau_values[ti];
        double tau_h = omega * tau_s;
        double t_sim_hat = omega * 20.0;

        double vs = 0.0, vs2 = 0.0;
        for (int p = 0; p < n_particles; p++) {
            RatchetSimulator sim(p + ti * n_particles, alpha, D_hat, tau_h);
            auto traj = sim.simulate(t_sim_hat, dt_hat, false);
            double v = (traj.back() - traj.front()) * L * 1e6 / 20.0;
            vs += v;
            vs2 += v * v;
        }
        v_avgs[ti] = vs / n_particles;
        v_stds[ti] = std::sqrt(vs2 / n_particles - v_avgs[ti] * v_avgs[ti]);

        #pragma omp critical
        {
            done++;
            std::cout << "\r[" << done << "/" << total << "] tau="
                      << tau_s << "s  v=" << v_avgs[ti] << " um/s" << std::flush;
        }
    }
    std::cout << "\n";

    // Write velocity data
    std::ofstream vel_file("task10_velocity.dat");
    vel_file << "# tau_phys(s) v_avg(um/s) v_std(um/s)\n";
    for (int ti = 0; ti < total; ti++)
        vel_file << tau_values[ti] << " " << v_avgs[ti] << " " << v_stds[ti] << "\n";

    return 0;
}