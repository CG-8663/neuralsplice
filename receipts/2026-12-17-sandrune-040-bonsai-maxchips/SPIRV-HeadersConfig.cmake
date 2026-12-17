# Reproduces what Arch's spirv-headers package adds over the upstream headers: one imported interface
# target. The M4 Max lacks that package; this file is found through CMAKE_PREFIX_PATH and installs nothing.
if(TARGET SPIRV-Headers::SPIRV-Headers)
  return()
endif()
get_filename_component(_sph_prefix "${CMAKE_CURRENT_LIST_FILE}" PATH)   # .../share/cmake/SPIRV-Headers
get_filename_component(_sph_prefix "${_sph_prefix}" PATH)                # .../share/cmake
get_filename_component(_sph_prefix "${_sph_prefix}" PATH)                # .../share
get_filename_component(_sph_prefix "${_sph_prefix}" PATH)                # prefix
add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)
set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES "${_sph_prefix}/include")
unset(_sph_prefix)
