#ifndef INTEGRATOR_H
#define INTEGRATOR_H

#include "System.h"
#include <random>

class Ewald;

class BAOAB {
public:
    BAOAB(double gamma = 0.1, unsigned int seed = 42);
    void step(System& sys, double dt, double T, Ewald* ewald = nullptr);

private:
    double gamma;  // friction coefficient (ps^-1)
    std::mt19937 rng;
    std::normal_distribution<double> normal_dist;

    void B_step(System& sys, double dt_half);
    void A_step(System& sys, double dt_half);
    void O_step(System& sys, double dt, double T);
};

#endif
