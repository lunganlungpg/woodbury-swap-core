"""Builds the compiled engine. Everything else is in pyproject.toml."""

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "swapcore._core",
            ["src/bindings/module.cpp"],
            include_dirs=["include"],
            cxx_std=17,
            extra_compile_args=["-O3"],
        )
    ]
)
