#include <cmath>
#include <random>

// Reduced-units ratchet potential U_hat(x_hat, t_hat)
double potential(double x_hat, double t_hat, double alpha, double tau_hat, bool disableFlashing = false) {
    // Map position into [0, 1)
    double x_mod = std::fmod(x_hat, 1.0);
    if (x_mod < 0.0) {
        x_mod += 1.0;
    }
    
    // Sawtooth shape within one period
    double U_r;
    if (x_mod < alpha) {
        U_r = x_mod / alpha;
    } else {
        U_r = (1.0 - x_mod) / (1.0 - alpha);
    }
    
    double t_mod = std::fmod(t_hat, tau_hat);
    if (t_mod < 0.0) {
        t_mod += tau_hat;
    }

    // Flashing: off for first 3/4 of period, on for last 1/4
    double f;
    if (disableFlashing) {
        f = 1.0;
    } else {
        f = (t_mod < 0.75 * tau_hat) ? 0.0 : 1.0;
    }
    
    return U_r * f;
}

// Reduced-units force F_hat = -dU_hat/dx_hat
double force(double x_hat, double t_hat, double alpha, double tau_hat, bool disableFlashing = false) {
    // Map position into [0, 1)
    double x_mod = std::fmod(x_hat, 1.0);
    if (x_mod < 0.0){
        x_mod += 1.0;
    }
    
    // Calculate force
    double F_r;
    if (x_mod < alpha) {
        F_r = -1.0 / alpha;
    } else {
        F_r = +1.0 / (1.0 - alpha);
    }
    
    double t_mod = std::fmod(t_hat, tau_hat);
    if (t_mod < 0.0) {
        t_mod += tau_hat;
    }

    // Flashing: off for first 3/4 of period, on for last 1/4
    double f;
    if (disableFlashing) {
        f = 1.0;
    } else {
        f = (t_mod < 0.75 * tau_hat) ? 0.0 : 1.0;
    }
    
    return F_r * f;
}

// Box Müller
class GaussianRNG 
{   
public:
    GaussianRNG(uint64_t seed) : engine(seed) {}
    
    double sample() {
        if (has_cached) {
            has_cached = false;
            return cached;
        }
        // Avoid log(0) by ensuring u1 > 0
        double u1, u2;
        do { u1 = uniform(engine); } while (u1 == 0.0);
        u2 = uniform(engine);
        
        double r = std::sqrt(-2.0 * std::log(u1));
        double theta = 2.0 * M_PI * u2;
        
        cached = r * std::sin(theta);
        has_cached = true;
        return r * std::cos(theta);
    }

private:
    std::mt19937_64 engine;
    std::uniform_real_distribution<double> uniform{0.0, 1.0};
    double cached;
    bool has_cached = false;
};

// Ratchet simulator
class RatchetSimulator
{
public:
    RatchetSimulator(uint64_t seed, double alpha, double D_hat, double tau_hat) 
    : rng(seed), alpha(alpha), D_hat(D_hat), tau_hat(tau_hat) {}

    // Euler step
    double step(double x_hat, double t_hat, double dt_hat, bool disableFlashing = false) {
        double F = force(x_hat, t_hat, alpha, tau_hat, disableFlashing);
        double xi = rng.sample();
        return x_hat + F * dt_hat + std::sqrt(2.0 * D_hat * dt_hat) * xi;
    }

    // Run trajectory
    std::vector<double> simulate(double t_max_hat, double dt_hat, bool disableFlashing = false) {
        int n_steps = static_cast<int>(t_max_hat / dt_hat);
        std::vector<double> trajectory;
        trajectory.reserve(n_steps);

        double x = 0.0;
        for (int i = 0; i < n_steps; ++i) {
            double t = i * dt_hat;
            trajectory.push_back(x);
            x = step(x, t, dt_hat, disableFlashing);
        }

        return trajectory;
    }

private:
    GaussianRNG rng;
    double alpha;
    double D_hat;
    double tau_hat;
};