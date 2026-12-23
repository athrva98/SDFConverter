find_package(OpenMP REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(VTK CONFIG REQUIRED COMPONENTS
  CommonCore
  CommonDataModel
  FiltersCore
  ImagingCore
  IOGeometry
)

set(SDF_VTK_TARGETS
  VTK::CommonCore
  VTK::CommonDataModel
  VTK::FiltersCore
  VTK::ImagingCore
  VTK::IOGeometry
)

add_library(SDFConverterCore STATIC
  SDFConverter.cpp
  SDFConverter.h
  nanoflann.hpp
)

target_include_directories(SDFConverterCore PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(SDFConverterCore PUBLIC
  ${SDF_VTK_TARGETS}
  Eigen3::Eigen
  OpenMP::OpenMP_CXX
)

target_compile_features(SDFConverterCore PUBLIC cxx_std_17)

if(MSVC)
  target_compile_options(SDFConverterCore PRIVATE /W4 /permissive- /wd4267)
  target_compile_definitions(SDFConverterCore PUBLIC NOMINMAX _USE_MATH_DEFINES)
endif()

add_executable(SDFConverter
  main.cpp
)

target_link_libraries(SDFConverter PRIVATE
  SDFConverterCore
  VTK::IOGeometry
)

if(MSVC)
  target_compile_options(SDFConverter PRIVATE /W4 /permissive-)
endif()

if(WIN32)
  add_custom_command(TARGET SDFConverter POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      $<TARGET_RUNTIME_DLLS:SDFConverter>
      $<TARGET_FILE_DIR:SDFConverter>
    COMMAND_EXPAND_LISTS
  )
endif()
