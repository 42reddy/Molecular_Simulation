#ifndef NEIGHBOR_LIST_H
#define NEIGHBOR_LIST_H

#include "System.h"
#include <vector>

class NeighborList {
public:
    void build(System& sys);
    bool needs_rebuild(const System& sys);

private:
    std::vector<Vector3> r_last;
    double max_disp_sq = 0;
};

#endif
