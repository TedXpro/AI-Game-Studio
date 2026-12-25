@echo off
setlocal

set "GPP=C:\msys64\mingw64\bin\g++.exe"
if not exist "%GPP%" (
    set "GPP=g++"
)

if not exist "build" mkdir "build"

echo [1/2] Compiling tactical_squad.exe (C++20 + Win32 GDI)...
"%GPP%" -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude ^
    src/sim/tactical_map.cpp ^
    src/sim/simulation.cpp ^
    src/ai/pathfinder.cpp ^
    src/ai/goap_planner.cpp ^
    src/ai/squad_controller.cpp ^
    src/ai/tournament.cpp ^
    src/ai/replay_export.cpp ^
    src/view/canvas.cpp ^
    src/view/hud_overlay.cpp ^
    src/view/renderer.cpp ^
    src/main.cpp ^
    -static -lgdi32 -o build/tactical_squad.exe
if errorlevel 1 exit /b 1

echo [2/2] Compiling run_tests.exe (standards + unit tests)...
"%GPP%" -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude -I. ^
    src/sim/tactical_map.cpp ^
    src/sim/simulation.cpp ^
    src/ai/pathfinder.cpp ^
    src/ai/goap_planner.cpp ^
    tests/test_main.cpp ^
    -static -o build/run_tests.exe
if errorlevel 1 exit /b 1

echo Build succeeded: build\tactical_squad.exe and build\run_tests.exe
