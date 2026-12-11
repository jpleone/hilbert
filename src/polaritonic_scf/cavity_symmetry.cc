// SPDX-License-Identifier: LGPL-3.0-or-later
#include "cavity_symmetry.h"
#include <pybind11/stl.h>
#include <psi4/libmints/pointgrp.h>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace hilbert {
namespace {
// Retain operations that preserve the polarization axis, including reversal
// accompanied by photon parity. Native Abelian operations are Cartesian sign flips.
std::string cavity_subgroup(const std::shared_ptr<psi::PointGroup>& parent,
                            const std::array<double,3>& coupling) {
    if (!parent) throw std::invalid_argument("Missing cavity parent point group");
    for (double value:coupling)
        if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite cavity coupling");
    using namespace psi::PointGroups;
    const std::array<unsigned char,16> groups={C1,Ci,C2X,C2Y,C2Z,CsX,CsY,CsZ,
                                             D2,C2vX,C2vY,C2vZ,C2hX,C2hY,C2hZ,D2h};
    unsigned char best=C1;
    int best_order=1;
    for (auto bits:groups) {
        if ((bits & parent->bits())!=bits) continue;
        psi::PointGroup candidate(bits);
        auto table=candidate.char_table();
        bool compatible=true;
        for (int g=0;g<table.order() && compatible;++g) {
            const auto& operation=table.symm_operation(g);
            int character=0;
            for (int axis=0;axis<3;++axis) {
                for (int j=0;j<3;++j)
                    if (std::abs(operation[axis][j]-(axis==j?std::round(operation[axis][j]):0.0))>1e-12)
                        throw std::runtime_error("Unsupported non-diagonal cavity symmetry operation");
                if (coupling[axis]==0.0) continue;
                const int sign=static_cast<int>(std::round(operation[axis][axis]));
                if (character && character!=sign) compatible=false;
                character=sign;
            }
        }
        if (compatible && candidate.order()>best_order) {
            best=bits;best_order=candidate.order();
        }
    }
    return psi::PointGroup(best).full_name();
}

} // namespace

void export_cavity_symmetry(pybind11::module& m) {
    m.def("cavity_subgroup", &cavity_subgroup,
          pybind11::arg("parent"), pybind11::arg("coupling"));
}
} // namespace hilbert
