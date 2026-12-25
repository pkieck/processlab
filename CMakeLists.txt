cmake_minimum_required(VERSION 3.18)
project(processlab LANGUAGES CXX)
find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)
# Sweeps and band solves of the spray dryer.
nanobind_add_module(_sweep NOMINSIZE native/sweep.cpp)
install(TARGETS _sweep LIBRARY DESTINATION processlab/spraydryer)
