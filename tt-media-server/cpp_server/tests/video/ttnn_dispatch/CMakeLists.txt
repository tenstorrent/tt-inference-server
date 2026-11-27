cmake_minimum_required(VERSION 3.22)
project(ttnn_dispatch_micro CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(TT-Metalium REQUIRED)
find_package(TT-NN REQUIRED)

add_executable(ttnn_dispatch_micro micro_cpp.cpp)
target_link_libraries(ttnn_dispatch_micro PRIVATE TT::Metalium TTNN::TTNN)

add_executable(ttnn_block_cpp block_cpp.cpp)
target_link_libraries(ttnn_block_cpp PRIVATE TT::Metalium TTNN::TTNN)
# some ttnn operation headers (sdpa) include device-operation headers that the build tree does not install
target_include_directories(ttnn_block_cpp PRIVATE ${TTNN_SOURCE_INCLUDE})
# the ccl header from the source tree narrows integer types in an initializer list; clang rejects it by default
target_compile_options(ttnn_block_cpp PRIVATE -Wno-c++11-narrowing)

add_executable(ttnn_inspect_tensors_cpp inspect_tensors_cpp.cpp)
target_link_libraries(ttnn_inspect_tensors_cpp PRIVATE TT::Metalium TTNN::TTNN)
target_include_directories(ttnn_inspect_tensors_cpp PRIVATE ${TTNN_SOURCE_INCLUDE})
target_compile_options(ttnn_inspect_tensors_cpp PRIVATE -Wno-c++11-narrowing)
