// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <pybind11/pybind11.h>

namespace hilbert {
// Export cavity subgroup selection.
void export_cavity_symmetry(pybind11::module& module);
}
