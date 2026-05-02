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

    const int N = 100000;
    std::vector<double> snap_times = {0.5, 2.0, 5.0, 10.0};

    for (size_t ri = 0; ri < radii.size(); ri++) {
        double r = radii[ri];
        double gamma = 6 * M_PI * eta * r;
        double D_phys = kBT / gamma;
        double D_hat = kBT / Delta_U;
        double omega = Delta_U / (gamma * L * L);

        double dt_hat = 0.1 * alpha / (1.0 / alpha + 4 * std::sqrt(2 * D_hat));

        std::vector<double> snap_hat(snap_times.size());
        for (size_t s = 0; s < snap_times.size(); s++)
            snap_hat[s] = omega * snap_times[s];

        double t_max_hat = snap_hat.back();

        std::vector<std::vector<double>> positions(snap_times.size(), std::vector<double>(N));

        #pragma omp parallel for schedule(dynamic)
        for (int p = 0; p < N; p++) {
            GaussianRNG rng(p + ri * N);
            double x_hat = 0.0;
            double t_hat = 0.0;
            size_t next_snap = 0;

            int n_steps = static_cast<int>(t_max_hat / dt_hat);
            for (int n = 0; n < n_steps && next_snap < snap_times.size(); n++) {
                x_hat += std::sqrt(2 * D_hat * dt_hat) * rng.sample();
                t_hat += dt_hat;

                if (t_hat >= snap_hat[next_snap]) {
                    positions[next_snap][p] = x_hat * L * 1e6;  // µm
                    next_snap++;
                }
            }
            for (; next_snap < snap_times.size(); next_snap++)
                positions[next_snap][p] = x_hat * L * 1e6;
        }

        for (size_t s = 0; s < snap_times.size(); s++) {
            std::ofstream file("task12_" + labels[ri] + "_t" + std::to_string(snap_times[s]) + ".dat");
            for (int p = 0; p < N; p++)
                file << positions[s][p] << "\n";
        }

        // Write D_phys for plotting
        std::ofstream pfile("task12_" + labels[ri] + "_params.dat");
        pfile << D_phys << " " << N << "\n";

        std::cout << labels[ri] << ": D_phys = " << D_phys << " m^2/s\n";
    }

    return 0;
}