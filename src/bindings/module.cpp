#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "swapcore/engine.hpp"

namespace py = pybind11;
using swapcore::Engine;

PYBIND11_MODULE(_core, m) {
  m.doc() = "Compiled swap engine";
  py::class_<Engine>(m, "Engine")
      .def_static("blocks", &Engine::blocks)
      .def_static("kernel",
                  [](std::vector<int> d, py::array_t<double, py::array::c_style | py::array::forcecast> M,
                     std::vector<int> g, int v) {
                    return Engine::kernel(std::move(d), swapcore::Vec(M.data(), M.data() + M.size()),
                                          std::move(g), v);
                  })
      .def_property_readonly("value", &Engine::value)
      .def_property_readonly("treatment", &Engine::treatment)
      .def("gain", &Engine::gain)
      .def("gains",
           [](const Engine& e, py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> a,
              py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> b) {
             if (a.size() != b.size()) throw std::invalid_argument("i and j must have equal length");
             py::array_t<double> out(a.size());
             const auto *i = a.data(), *j = b.data();
             double* o = out.mutable_data();
             for (py::ssize_t t = 0; t < a.size(); ++t)
               o[t] = i[t] < 0 || j[t] < 0 ? -swapcore::kInf
                                           : e.gain(static_cast<std::size_t>(i[t]), static_cast<std::size_t>(j[t]));
             return out;
           })
      .def("swap", &Engine::swap)
      .def("refresh", &Engine::refresh)
      .def("drift", &Engine::drift)
      .def("trace_bound", &Engine::trace_bound)
      .def("optimise", &Engine::optimise, py::arg("evaluations"), py::arg("seed"), py::arg("batch") = 0,
           py::call_guard<py::gil_scoped_release>());
  m.def("block_bound", &swapcore::block_bound);
}
