#include "NeighborList.h"
#include "../params.h"
#include <cmath>

void NeighborList::build(System& sys) {
    const int N = sys.n();

    // Make sure the neighbor list storage has the correct size.
    if (sys.neighbor_list.size() != static_cast<size_t>(N)) {
        sys.neighbor_list.resize(N);
    }

    // Clear the lists ONCE, before constructing them.
    for (auto& nlist : sys.neighbor_list) {
        nlist.clear();
    }

    // Build Verlet neighbor list.
    //
    // We only examine i < j, then add each pair to both lists.
    // r_list = r_cut + r_skin, so every pair that could enter the
    // cutoff before the next rebuild is included.
    const double r_list = params::r_list;
    const double r_list_sq = r_list * r_list;
    const double box = params::box_size;
    const double half_box = 0.5 * box;

    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {

            Vector3 dr = sys.particles[j].r - sys.particles[i].r;

            // Minimum-image convention.
            if (dr.x > half_box)
                dr.x -= box;
            else if (dr.x < -half_box)
                dr.x += box;

            if (dr.y > half_box)
                dr.y -= box;
            else if (dr.y < -half_box)
                dr.y += box;

            if (dr.z > half_box)
                dr.z -= box;
            else if (dr.z < -half_box)
                dr.z += box;

            // Avoid sqrt: compare squared distances.
            if (dr.norm2() < r_list_sq) {
                sys.neighbor_list[i].push_back(j);
                sys.neighbor_list[j].push_back(i);
            }
        }
    }

    // Store the positions at which this neighbor list was constructed.
    if (r_last.size() != static_cast<size_t>(N)) {
        r_last.resize(N);
    }

    for (int i = 0; i < N; ++i) {
        r_last[i] = sys.particles[i].r;
    }

    max_disp_sq = 0.0;
}


bool NeighborList::needs_rebuild(const System& sys) {
    const int N = sys.n();

    if (r_last.size() != static_cast<size_t>(N)) {
        return true;
    }

    const double box = params::box_size;
    const double half_box = 0.5 * box;

    double max_disp = 0.0;

    for (int i = 0; i < N; ++i) {

        Vector3 dr = sys.particles[i].r - r_last[i];

        // Minimum-image displacement.
        if (dr.x > half_box)
            dr.x -= box;
        else if (dr.x < -half_box)
            dr.x += box;

        if (dr.y > half_box)
            dr.y -= box;
        else if (dr.y < -half_box)
            dr.y += box;

        if (dr.z > half_box)
            dr.z -= box;
        else if (dr.z < -half_box)
            dr.z += box;

        double disp_sq = dr.norm2();

        if (disp_sq > max_disp * max_disp) {
            max_disp = std::sqrt(disp_sq);
        }
    }

    max_disp_sq = max_disp;

    // Rebuild when the maximum particle displacement exceeds
    // half of the Verlet list skin.
    return max_disp > 0.5 * params::r_skin;
}
