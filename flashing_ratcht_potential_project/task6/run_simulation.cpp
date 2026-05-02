#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>

#include "../Utils.h"

int main() {
    // Physical parameters
    const double r1 = 12e-9;                        // m
    const double L = 20e-6;                         // m
    const double alpha = 0.2;
    const double eta = 1e-3;                        // Pa·s
    const double kBT = 26e-3 * 1.602176634e-19;     // J (26 meV)
    const double Delta_U = 80 * 1.602176634e-19;    // J (80 eV)
    
    // Derived quantities
    const double gamma = 6 * M_PI * eta * r1;       // Stoke's law
    const double omega = Delta_U / (gamma * L * L);
    const double D_hat = kBT / Delta_U;             // D_hat << 1 => potential dominates, particle trapped; D_hat >> 1 => noise dominates, free diffusion
    
    std::cout << "Physical parameters:\n";
    std::cout << "D_hat = " << D_hat << "\n";
    std::cout << "omega = " << omega << " rad/s\n";
    
    // Time step criterion from Eq. 2.8
    const double max_force = 1.0 / alpha;  // max |dU/dx|
    const double dt_hat_max = alpha / (max_force + 4 * std::sqrt(2 * D_hat));
    const double dt_hat = 0.1 * dt_hat_max;  // Safety factor 0.1
    
    std::cout << "dt_hat_max = " << dt_hat_max << "\n";
    std::cout << "dt_hat (used) = " << dt_hat << "\n";
    
    // Flashing period (tau = 1.0 s initially)
    const double tau_physical = 1.0;  // seconds
    const double tau_hat = omega * tau_physical;
    
    std::cout << "tau (physical) = " << tau_physical << " s\n";
    std::cout << "tau_hat = " << tau_hat << "\n";
    
    // Simulation time
    const double t_max_physical = 20.0;  // seconds
    const double t_max_hat = omega * t_max_physical;
    
    // Run simulation
    RatchetSimulator sim(42, alpha, D_hat, tau_hat);
    auto trajectory = sim.simulate(t_max_hat, dt_hat, true);
    
    // Save trajectory to file
    std::ofstream file("trajectory_80eV.dat");
    for (size_t i = 0; i < trajectory.size(); i++) {
        double t_hat = i * dt_hat;
        double t_phys = t_hat / omega;
        double x_phys = trajectory[i] * L;
        file << t_phys << " " << x_phys * 1e6 << "\n";  // time(s), position(μm)
    }
    file.close();
    
    std::cout << "\nSimulation complete. Output: trajectory.dat\n";
    std::cout << "Columns: time(s)  position(μm)\n"; 
    
    return 0;
}