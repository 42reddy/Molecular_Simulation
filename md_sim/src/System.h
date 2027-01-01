#ifndef SYSTEM_H
#define SYSTEM_H

#include "Vector3.h"
#include "../params.h"
#include <vector>
#include <string>

struct Particle {
    Vector3 r, v, f;
    Vector3 image;  // number of box-length shifts applied by periodic BC, for unwrapping
    double q = 0;  // charge
    double m = 1;  // mass (default to 1 amu)
    int type = 0;  // 0 = carbon, 1 = hydrogen

    Particle() = default;
};

// Dihedral i-j-k-l with V = v2/2 (1 - cos 2 phi)
struct Torsion {
    int i, j, k, l;
    double v2;
};

class NeighborList;

class System {
public:
    std::vector<Torsion> torsions;  // proper and improper
    std::vector<Particle> particles;
    std::vector<std::vector<int>> bonds;     // C-C and C-H bonds
    std::vector<std::vector<int>> angles;    // C-C-C and C-C-H angles
    std::vector<std::vector<int>> dihedrals; // Dihedral partners (1-4 pairs)
    std::vector<std::vector<int>> neighbor_list;
    std::vector<std::vector<double>> scaling;  // [i][j]: scaling factor for nonbonded (0.0=excluded, 0.5=1-4, 1.0=normal)

    double E_kinetic = 0;
    double E_potential = 0;
    double T_inst = 0;

    System();
    ~System();
    void build_torsions();

    void initialize_water();
    void apply_periodic_bc();
    void compute_forces();
    void reset_forces();
    void build_exclusions();
    void save_configuration(const std::string& filename) const;

    double temperature() const;
    double total_energy() const { return E_kinetic + E_potential; }

    int n() const { return particles.size(); }

    Vector3 unwrapped_position(int i) const {
        return particles[i].r + particles[i].image * params::box_size;
    }

    void print_bond_angle_diagnostics() const;

private:
    NeighborList* neighbor_list_obj = nullptr;
};

#endif
