if(NOT DEFINED CONVERTER OR NOT DEFINED WORK_DIR)
  message(FATAL_ERROR "CONVERTER and WORK_DIR are required")
endif()

file(MAKE_DIRECTORY "${WORK_DIR}")

# --help should succeed.
execute_process(
  COMMAND "${CONVERTER}" --help
  RESULT_VARIABLE help_result
  OUTPUT_QUIET
  ERROR_QUIET
)
if(NOT help_result EQUAL 0)
  message(FATAL_ERROR "Expected --help to exit 0, got ${help_result}")
endif()

# Missing arguments should fail.
execute_process(
  COMMAND "${CONVERTER}"
  RESULT_VARIABLE missing_result
  OUTPUT_QUIET
  ERROR_QUIET
)
if(missing_result EQUAL 0)
  message(FATAL_ERROR "Expected no-argument invocation to fail")
endif()

# Unknown options should fail instead of being ignored.
execute_process(
  COMMAND "${CONVERTER}" "${WORK_DIR}/missing.stl" "${WORK_DIR}/out.stl" --bogus
  RESULT_VARIABLE bogus_result
  OUTPUT_QUIET
  ERROR_QUIET
)
if(bogus_result EQUAL 0)
  message(FATAL_ERROR "Expected unknown option to fail")
endif()

# Non-existent input should fail cleanly.
execute_process(
  COMMAND "${CONVERTER}" "${WORK_DIR}/missing.stl" "${WORK_DIR}/out.stl"
  RESULT_VARIABLE nonexistent_result
  OUTPUT_QUIET
  ERROR_QUIET
)
if(nonexistent_result EQUAL 0)
  message(FATAL_ERROR "Expected missing input file to fail")
endif()

set(INPUT_STL "${WORK_DIR}/tetra.stl")
set(OUTPUT_STL "${WORK_DIR}/tetra_out.stl")
file(WRITE "${INPUT_STL}" "solid tetra
facet normal 0 0 -1
  outer loop
    vertex 0 0 0
    vertex 0 1 0
    vertex 1 0 0
  endloop
endfacet
facet normal 0 -1 0
  outer loop
    vertex 0 0 0
    vertex 1 0 0
    vertex 0 0 1
  endloop
endfacet
facet normal 1 1 1
  outer loop
    vertex 1 0 0
    vertex 0 1 0
    vertex 0 0 1
  endloop
endfacet
facet normal -1 0 0
  outer loop
    vertex 1 0 0
    vertex 0 1 0
    vertex 0 0 0
  endloop
endfacet
endsolid tetra
")

file(REMOVE "${OUTPUT_STL}")
execute_process(
  COMMAND "${CONVERTER}" "${INPUT_STL}" "${OUTPUT_STL}"
    --min-voxel-size 0.25
    --max-voxel-size 0.25
    --max-grid-cells 2000000
    --smoothing-iterations 2
    --num-threads 2
    --no-surface-cleanup
  RESULT_VARIABLE convert_result
  OUTPUT_VARIABLE convert_output
  ERROR_VARIABLE convert_error
)
if(NOT convert_result EQUAL 0)
  message(FATAL_ERROR "Conversion failed (${convert_result}): ${convert_output}\n${convert_error}")
endif()

if(NOT EXISTS "${OUTPUT_STL}")
  message(FATAL_ERROR "Conversion did not produce output STL ${OUTPUT_STL}")
endif()

file(SIZE "${OUTPUT_STL}" output_size)
if(output_size LESS 84)
  message(FATAL_ERROR "Output STL is unexpectedly small: ${output_size} bytes")
endif()

message(STATUS "CLI test passed (output ${output_size} bytes)")
