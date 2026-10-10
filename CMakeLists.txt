cmake_minimum_required(VERSION 3.16)
project(ArcFaceLivePi CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui dnn)

# ---- ONNX Runtime (prebuilt package from github.com/microsoft/onnxruntime/releases) ----
# scripts/install_pi.sh downloads it into third_party/ and passes -DORT_DIR=... automatically.
set(ORT_DIR "" CACHE PATH "Root of the extracted ONNX Runtime package (contains include/ and lib/)")
if(NOT ORT_DIR)
  message(FATAL_ERROR "Set -DORT_DIR=<extracted onnxruntime folder>  (or just run scripts/install_pi.sh)")
endif()
find_library(ORT_LIB NAMES onnxruntime PATHS "${ORT_DIR}/lib" NO_DEFAULT_PATH REQUIRED)

add_library(arcface_core STATIC
  src/face_engine.cpp
  src/liveness.cpp
  src/attendance.cpp
  src/xlsx.cpp
  src/report.cpp
  src/hud.cpp
  src/camera.cpp
  src/object_detector.cpp)
target_include_directories(arcface_core PUBLIC src "${ORT_DIR}/include" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(arcface_core PUBLIC ${OpenCV_LIBS} "${ORT_LIB}" Threads::Threads)

add_executable(arcface_live src/main.cpp)
target_link_libraries(arcface_live PRIVATE arcface_core)

add_executable(enroll tools/enroll.cpp)
target_link_libraries(enroll PRIVATE arcface_core)

# Find libonnxruntime.so next to the project without touching LD_LIBRARY_PATH
set_target_properties(arcface_live enroll PROPERTIES BUILD_RPATH "${ORT_DIR}/lib" INSTALL_RPATH "$ORIGIN;${ORT_DIR}/lib")
