find_package(VTK CONFIG REQUIRED COMPONENTS FiltersSources)

add_executable(sdf_converter_tests
  sdf_converter_tests.cpp
)

target_link_libraries(sdf_converter_tests PRIVATE
  SDFConverterCore
  VTK::FiltersSources
)

if(MSVC)
  target_compile_options(sdf_converter_tests PRIVATE /W4 /permissive-)
endif()

if(WIN32)
  add_custom_command(TARGET sdf_converter_tests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      $<TARGET_RUNTIME_DLLS:sdf_converter_tests>
      $<TARGET_FILE_DIR:sdf_converter_tests>
    COMMAND_EXPAND_LISTS
  )
endif()

add_test(NAME sdf_converter_tests COMMAND sdf_converter_tests)

add_test(
  NAME sdf_converter_cli_tests
  COMMAND ${CMAKE_COMMAND}
    -DCONVERTER=$<TARGET_FILE:SDFConverter>
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli_test
    -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.cmake
)
