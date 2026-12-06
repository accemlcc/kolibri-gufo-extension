# Aleph Alpha Kolibri 1.1 / Bienenelfe 1.1 (kolibri1) external model extension.

# Host side: artifact probe, chat template, tool syntax, tokenizer, registration.
gufo_extension_target(
  NAME gufo_kolibri1
  SOURCES
    chat_template.cpp
    extension.cpp
    probe.cpp
    runtime/tokenizer.cpp
    text_contract.cpp
    tool_calls.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    PkgConfig::icu-uc
)

if(TARGET gufo_kolibri1)
  target_include_directories(gufo_kolibri1 PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
  if(ENGINE_ENABLE_HIP)
    set_property(SOURCE "${GUFO_EXTENSION_BUILD_ROOT}/extension.cpp"
      APPEND PROPERTY COMPILE_DEFINITIONS ENGINE_ENABLE_HIP=1)
  endif()
endif()

# Device side: HIP kernels and runtime.
gufo_extension_target(
  NAME gufo_kolibri1_hip
  SOURCES
    runtime/kolibri_forward.cpp
    runtime/kolibri_model.cpp
  LINK_LIBRARIES
    gufo_kolibri1
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    roc::hipblas
    Threads::Threads
)

if(TARGET gufo_kolibri1_hip)
  gufo_extension_hip_sources(gufo_kolibri1_hip
    SOURCES
      kernels/rocm/kolibri_f16_mm.hip.cpp
      kernels/rocm/kolibri_gemv.hip.cpp
      kernels/rocm/kolibri_kernels.hip.cpp
  )
  target_compile_options(gufo_kolibri1_hip PRIVATE
    -O3 $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>)
  target_include_directories(gufo_kolibri1_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
endif()

# Serving runner, component cache continuation, and provider.
gufo_extension_target(
  NAME gufo_kolibri1_text
  SOURCES
    continuation_adapter.cpp
    provider.cpp
    runner.cpp
  LINK_LIBRARIES
    gufo_kolibri1_hip
    gufo_kolibri1
    gufo_ext_cache
    gufo_ext_runtime
    gufo_ext_hip
)
if(TARGET gufo_kolibri1_text)
  target_compile_options(gufo_kolibri1_text PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)
endif()

# Probes against a model GGUF: built by `kolibri1_probes`.
if(BUILD_TESTING AND NOT TARGET kolibri1_probes)
  add_custom_target(kolibri1_probes)
endif()
gufo_extension_target(
  NAME kolibri1_eval_probe
  SOURCES tools/probe/eval_probe.cpp
  LINK_LIBRARIES gufo_kolibri1_hip gufo_kolibri1 gufo_ext_hip gufo_ext_core gufo_ext_runtime
)
if(TARGET kolibri1_eval_probe)
  set_target_properties(kolibri1_eval_probe PROPERTIES
    EXCLUDE_FROM_ALL TRUE OUTPUT_NAME kolibri1_eval_probe)
  add_dependencies(kolibri1_probes kolibri1_eval_probe)
endif()

# Tests.
if(BUILD_TESTING AND NOT TARGET kolibri1_tests)
  add_custom_target(kolibri1_tests)
endif()

function(_kolibri1_test name labels)
  cmake_parse_arguments(ARG "" "" "LINK_LIBRARIES" ${ARGN})
  set(target kolibri1_${name}_test)
  gufo_extension_target(
    NAME ${target}
    SOURCES tests/${name}_test.cpp
    LINK_LIBRARIES ${ARG_LINK_LIBRARIES} gufo_ext_runtime
  )
  if(NOT TARGET ${target})
    return()
  endif()
  add_test(NAME kolibri1.${name} COMMAND ${target})
  set_tests_properties(kolibri1.${name} PROPERTIES
    LABELS "kolibri1;${labels}" SKIP_RETURN_CODE 77)
  add_dependencies(kolibri1_tests ${target})
endfunction()

_kolibri1_test(chat_template "cpu;tokenization;tools"
  LINK_LIBRARIES gufo_kolibri1 gufo_ext_core)
_kolibri1_test(kernels "hip;gpu;gfx1151"
  LINK_LIBRARIES gufo_kolibri1_hip gufo_ext_hip)

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/kolibri1)
