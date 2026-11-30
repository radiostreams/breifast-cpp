#pragma once

#include <pybind11/pybind11.h>

/**
 * \brief Registers the spectron bindings (SpectronConfig, process_plane_spectron, max_to_std_ratio) on `m`.
 *
 * \param m  the extension module to add them to
 */
void init_spectron_bindings(pybind11::module_ &m);
