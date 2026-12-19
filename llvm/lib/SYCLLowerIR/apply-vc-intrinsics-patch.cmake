# Applies PATCH_FILE to the vc-intrinsics checkout in the current directory
# with GIT_EXECUTABLE, skipping it if it is already applied, so re-running the
# FetchContent patch step is idempotent.
execute_process(
  COMMAND ${GIT_EXECUTABLE} apply --ignore-whitespace --reverse --check
          ${PATCH_FILE}
  RESULT_VARIABLE already_applied
  OUTPUT_QUIET ERROR_QUIET)
if(already_applied EQUAL 0)
  message(STATUS "vc-intrinsics: ${PATCH_FILE} already applied")
  return()
endif()

execute_process(
  COMMAND ${GIT_EXECUTABLE} apply --ignore-whitespace ${PATCH_FILE}
  RESULT_VARIABLE apply_result)
if(NOT apply_result EQUAL 0)
  message(FATAL_ERROR "vc-intrinsics: failed to apply ${PATCH_FILE}")
endif()
message(STATUS "vc-intrinsics: applied ${PATCH_FILE}")
