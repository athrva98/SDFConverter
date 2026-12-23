find_package(VTK CONFIG REQUIRED COMPONENTS FiltersSources)

add_executable(sdf_converter_bench
  sdf_benchmark.cpp
)

target_link_libraries(sdf_converter_bench PRIVATE
  SDFConverterCore
  VTK::FiltersSources
)

if(MSVC)
  target_compile_options(sdf_converter_bench PRIVATE /W4 /permissive-)
endif()

if(WIN32)
  add_custom_command(TARGET sdf_converter_bench POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      $<TARGET_RUNTIME_DLLS:sdf_converter_bench>
      $<TARGET_FILE_DIR:sdf_converter_bench>
    COMMAND_EXPAND_LISTS
  )
endif()
