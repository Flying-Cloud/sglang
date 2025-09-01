cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(sgl_runtime LANGUAGES CXX CUDA)

# CXX
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

# CUDA
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
set_property(GLOBAL PROPERTY CUDA_SEPARABLE_COMPILATION ON)

message(STATUS "Detected CUDA_VERSION=${CUDA_VERSION}")
if ("${CUDA_VERSION}" VERSION_GREATER_EQUAL "13.0")
    message("CUDA_VERSION ${CUDA_VERSION} >= 13.0")
elseif ("${CUDA_VERSION}" VERSION_GREATER_EQUAL "12.8")
    message("CUDA_VERSION ${CUDA_VERSION} >= 12.8")
elseif ("${CUDA_VERSION}" VERSION_GREATER_EQUAL "12.4")
    message("CUDA_VERSION ${CUDA_VERSION} >= 12.4")
elseif ("${CUDA_VERSION}" VERSION_GREATER_EQUAL "12.1")
    message("CUDA_VERSION ${CUDA_VERSION} >= 12.1")
elseif ("${CUDA_VERSION}" VERSION_GREATER_EQUAL "11.8")
    message("CUDA_VERSION ${CUDA_VERSION} >= 11.8")
endif()

# Find required packages
find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 REQUIRED)

# CUDA support
find_package(CUDA QUIET)
find_package(CUDAToolkit REQUIRED)
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
add_definitions(-DKTRANSFORMERS_USE_CUDA)

# Include directories
include_directories(csrc)
include_directories(csrc/cpu_backend)
include_directories(csrc/gpu_backend)

# Source files
file(GLOB_RECURSE CPU_BACKEND_SOURCES
    "csrc/cpu_backend/*.cpp"
    "csrc/cpu_backend/*.cc"
)

# Remove the ext_bindings.cpp from CPU_BACKEND_SOURCES to avoid duplicate
list(FILTER CPU_BACKEND_SOURCES EXCLUDE REGEX ".*ext_bindings\\.cpp$")

# GPU Backend source files
file(GLOB_RECURSE GPU_BACKEND_SOURCES
    "csrc/gpu_backend/*.cpp"
    "csrc/gpu_backend/*.cc"
)

# Create the pybind11 module for CPU backend
pybind11_add_module(cpuinfer_ext
    csrc/cpu_backend/ext_bindings.cpp
    ${CPU_BACKEND_SOURCES}
)

# Create the pybind11 module for GPU backend
if(CUDA_FOUND)
    pybind11_add_module(gpucuda_ext
        csrc/gpu_backend/async_memcpy.cpp
        ${GPU_BACKEND_SOURCES}
    )
endif()

# Compiler-specific options for CPU module
target_compile_definitions(cpuinfer_ext PRIVATE VERSION_INFO=${EXAMPLE_VERSION_INFO})

# CUDA specific settings
if(CUDA_FOUND)
    # GPU backend CUDA settings
    if(TARGET gpucuda_ext)
        set_property(TARGET gpucuda_ext PROPERTY CUDA_SEPARABLE_COMPILATION ON)
        target_link_libraries(gpucuda_ext PRIVATE
            CUDA::cudart
            CUDA::cuda_driver
            ${CUDA_LIBRARIES}
        )
        target_compile_definitions(gpucuda_ext PRIVATE VERSION_INFO=${EXAMPLE_VERSION_INFO})
    endif()
endif()

# Set properties
set_target_properties(cpuinfer_ext PROPERTIES
    CXX_VISIBILITY_PRESET "hidden"
    CUDA_VISIBILITY_PRESET "hidden"
)

if(TARGET gpucuda_ext)
    set_target_properties(gpucuda_ext PROPERTIES
        CXX_VISIBILITY_PRESET "hidden"
        CUDA_VISIBILITY_PRESET "hidden"
    )
endif()



# Installation
include(GNUInstallDirs)

# Install the extension modules to the Python package directory
install(TARGETS cpuinfer_ext
    LIBRARY DESTINATION python/sgl_runtime
)

if(TARGET gpucuda_ext)
    install(TARGETS gpucuda_ext
        LIBRARY DESTINATION python/sgl_runtime
    )
endif()
