cmake_minimum_required(VERSION 3.14)
project(rl_vision LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(RL_VISION_BUILD_TESTS "Build rl_vision unit tests" ON)
option(RL_VISION_BUILD_EXAMPLES "Build rl_vision demo & latency benchmark" ON)

find_package(Threads REQUIRED)

add_library(rl_vision STATIC
    src/green_beacon_detector.cpp
    src/beacon_kalman_tracker.cpp
    src/yolo_gate.cpp
    src/rl_vision_frontend.cpp
    src/rl_policy_runner.cpp
    src/uart_v2_codec.cpp
)

target_link_libraries(rl_vision PUBLIC Threads::Threads)

target_include_directories(rl_vision
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(rl_vision PRIVATE /W4)
else()
    target_compile_options(rl_vision PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(RL_VISION_BUILD_TESTS)
    enable_testing()
    add_executable(test_rl_vision tests/test_rl_vision.cpp)
    target_link_libraries(test_rl_vision PRIVATE rl_vision)
    add_test(NAME test_rl_vision COMMAND test_rl_vision)
endif()

if(RL_VISION_BUILD_EXAMPLES)
    add_executable(nano_rl_vision_demo examples/nano_rl_vision_demo.cpp)
    target_link_libraries(nano_rl_vision_demo PRIVATE rl_vision)

    add_executable(rl_policy_comm_verify examples/rl_policy_comm_verify.cpp)
    target_link_libraries(rl_policy_comm_verify PRIVATE rl_vision)
endif()
