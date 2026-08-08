#ifndef THERMOSTAT_H
#define THERMOSTAT_H

#include "System.h"
#include <random>

class LangevinThermostat {
private:
    double gamma;  // friction coefficient (ps^-1)
    std::mt19937 rng;
    std::normal_distribution<double> normal_dist;

public:
    LangevinThermostat(double gamma = 0.1);

    void apply(System& sys, double dt, double T);
};

#endif
