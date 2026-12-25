cmake_minimum_required(VERSION 3.20)
project(goap_tactical_squad LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(squad_core STATIC
    src/sim/tactical_map.cpp
    src/sim/simulation.cpp
    src/ai/pathfinder.cpp
    src/ai/goap_planner.cpp
    src/ai/squad_controller.cpp
    src/ai/tournament.cpp
    src/ai/replay_export.cpp
)
target_include_directories(squad_core PUBLIC include)

if(WIN32)
    add_executable(tactical_squad
        src/view/canvas.cpp
        src/view/hud_overlay.cpp
        src/view/renderer.cpp
        src/main.cpp
    )
    target_link_libraries(tactical_squad PRIVATE squad_core gdi32)
endif()

add_executable(run_tests
    tests/test_main.cpp
)
target_include_directories(run_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(run_tests PRIVATE squad_core)

enable_testing()
add_test(NAME run_tests COMMAND run_tests --root ${CMAKE_CURRENT_SOURCE_DIR})
