cmake_minimum_required(VERSION 3.20)
project(onnx_bench CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /O2)
else()
    add_compile_options(-Wall -Wextra -O3)
endif()

# Point this at the unpacked ONNX Runtime release directory.
# Layout expected: ${ONNXRUNTIME_ROOT}/{include,lib}/...
# Download: https://github.com/microsoft/onnxruntime/releases (onnxruntime-win-x64-<ver>.zip)
if(NOT DEFINED ONNXRUNTIME_ROOT)
    if(DEFINED ENV{ONNXRUNTIME_ROOT})
        set(ONNXRUNTIME_ROOT $ENV{ONNXRUNTIME_ROOT})
    else()
        message(FATAL_ERROR "Set -DONNXRUNTIME_ROOT=<path to unpacked onnxruntime release>")
    endif()
endif()

message(STATUS "Using ONNX Runtime at: ${ONNXRUNTIME_ROOT}")

add_executable(bench
    src/main.cpp
    src/ModelFactory.cpp
    src/OrtModel.cpp
)

target_include_directories(bench PRIVATE
    src
    ${ONNXRUNTIME_ROOT}/include
)

if(WIN32)
    target_link_libraries(bench PRIVATE ${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib)
    # Copy the runtime DLL next to the exe so it can be launched directly.
    add_custom_command(TARGET bench POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll
            $<TARGET_FILE_DIR:bench>/onnxruntime.dll)
else()
    target_link_libraries(bench PRIVATE ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so)
endif()
