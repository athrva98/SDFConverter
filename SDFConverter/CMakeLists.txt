cmake_minimum_required(VERSION 3.15)

set(CMAKE_TOOLCHAIN_FILE "C:/vcpkg/scripts/buildsystems/vcpkg.cmake" CACHE STRING "Vcpkg toolchain file")

project("SDFConverter" LANGUAGES CXX)

# Windows-specific settings
if(WIN32)
    set(CMAKE_PREFIX_PATH "${CMAKE_PREFIX_PATH};C:/vcpkg/installed/x64-windows")
    link_directories("C:/vcpkg/installed/x64-windows/lib")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenMP
find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

# Find required packages
find_package(PkgConfig REQUIRED)
find_package(HWLOC QUIET)
find_package(VTK CONFIG REQUIRED)
find_package(OpenVDB CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(TBB CONFIG REQUIRED)

# Create executable
add_executable(${PROJECT_NAME}
    SDFConverter.cpp
)

# Link libraries
target_link_libraries(${PROJECT_NAME} PRIVATE
    ${VTK_LIBRARIES}
    OpenVDB::openvdb
    Eigen3::Eigen
    TBB::tbb
    TBB::tbbmalloc
    OpenMP::OpenMP_CXX
)

# Only link tbbbind if HWLOC is found
if(HWLOC_FOUND)
    target_link_libraries(${PROJECT_NAME} PRIVATE
        TBB::tbbbind_2_5
        TBB::tbbmalloc_proxy
    )
endif()

# Copy DLLs to output directory
if(WIN32)
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_RUNTIME_DLLS:${PROJECT_NAME}>
        $<TARGET_FILE_DIR:${PROJECT_NAME}>
        COMMAND_EXPAND_LISTS
    )
endif()
