# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
#
# The engine of a device (D17), which CMakeLists.txt includes in a tree of its own: albireo-training-engine-cuda, whose
# dlib computes on a graphics processor of NVIDIA (DLIB_USE_CUDA), or albireo-training-engine-openvino, whose dlib
# sends its operations to the NPU or the graphics processor of Intel through OpenVINO when the device computes them
# faster (DLIB_USE_NPU). Both are compiled for the processors of cpu-avx2 and built in bin/engines/<variant>, with the
# libraries their device loads (the runtime of CUDA and cuDNN, or that of OpenVINO, cmake/runtime_dependencies.cmake of
# Albireo) and their licenses in licenses/. The engine takes the version, the build and the architectures of the tree
# of the programs (ALBIREO_TRAINING_PROGRAMS_TREE), so that the worker of that tree takes it, and the build goes in
# build-stamp.txt beside it, which the tree of the programs checks before it takes the folder
# (cmake/device_engines.cmake, windows/payload.cmake).

if (WIN32 AND NOT MSVC)
   message(FATAL_ERROR "The engines of the devices are built with Visual Studio under Windows: CUDA compiles with it, "
      "and the runtime of OpenVINO exchanges objects of C++ built with it.")
endif()
set(build_file "${ALBIREO_TRAINING_PROGRAMS_TREE}/generated/training-build.cmake")
include("${build_file}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${build_file}")
if (NOT TRAINING_PROGRAMS_VERSION STREQUAL PROJECT_VERSION OR NOT TRAINING_PROGRAMS_STAMP MATCHES "^[0-9]+-[0-9a-f]+$")
   message(FATAL_ERROR "The tree of the programs ${ALBIREO_TRAINING_PROGRAMS_TREE} is of the version "
      "${TRAINING_PROGRAMS_VERSION}, these sources of ${PROJECT_VERSION}: configure it again from these sources.")
endif()
set(ALBIREO_TRAINING_BUILD_STAMP "${TRAINING_PROGRAMS_STAMP}")
configure_file(cmake/build_stamp.h.in ${CMAKE_BINARY_DIR}/generated/training_build_stamp.h @ONLY)
file(WRITE ${CMAKE_BINARY_DIR}/generated/build-stamp.txt.new "${TRAINING_PROGRAMS_STAMP}\n")
configure_file(${CMAKE_BINARY_DIR}/generated/build-stamp.txt.new ${CMAKE_BINARY_DIR}/generated/build-stamp.txt COPYONLY)

if (ALBIREO_TRAINING_ENGINE_CUDA)
   set(variant cuda)
   if (NOT DLIB_USE_CUDA)
      message(FATAL_ERROR "dlib could not be configured with CUDA (see the messages above): the engine cuda needs the "
         "toolkit of CUDA and cuDNN.")
   endif()
   find_package(CUDAToolkit REQUIRED)
else()
   set(variant openvino)
   if (NOT DLIB_USE_NPU)
      message(FATAL_ERROR "dlib could not be configured with OpenVINO (see the messages above): the engine openvino "
         "needs the runtime of OpenVINO, from its archive or from pip install openvino (OpenVINO_DIR).")
   endif()
   # The products that the devices leave to the processor take the product of avx2_dlib.h, as in the engine cpu-avx2.
   target_compile_definitions(dlib PRIVATE DLIB_AVX2_GEMM)
endif()

set(engine albireo-training-engine-${variant})
set(engine_dir ${CMAKE_BINARY_DIR}/bin/engines/${variant})
set(sources ${TRAINING_ENGINE_CORE_SOURCES})
if (TRAINING_PROGRAMS_CYGNUS_M)
   list(APPEND sources core/model_cygnus_m.cpp)
endif()
add_library(${engine} SHARED ${sources})
target_include_directories(${engine} PRIVATE ${TRAINING_INCLUDE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_compile_definitions(${engine} PRIVATE ALBIREO_TRAINING_ENGINE_BUILD
   "ALBIREO_TRAINING_ENGINE_VARIANT=\"${variant}\"")
if (NOT TRAINING_PROGRAMS_CYGNUS_M)
   target_compile_definitions(${engine} PRIVATE ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
endif()
target_compile_options(${engine} PRIVATE ${TRAINING_WARNINGS})
# dlib carries the instructions of cpu-avx2 (USE_AVX2_INSTRUCTIONS) to the files that link it.
target_link_libraries(${engine} PRIVATE training_core dlib::dlib)
set_target_properties(${engine} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
   LIBRARY_OUTPUT_DIRECTORY ${engine_dir} RUNTIME_OUTPUT_DIRECTORY ${engine_dir})
foreach (cfg ${CMAKE_CONFIGURATION_TYPES})
   string(TOUPPER ${cfg} CFG)
   set_target_properties(${engine} PROPERTIES LIBRARY_OUTPUT_DIRECTORY_${CFG} ${engine_dir}
      RUNTIME_OUTPUT_DIRECTORY_${CFG} ${engine_dir})
endforeach()
# The build of the tree of the programs, beside the engine.
add_custom_command(TARGET ${engine} POST_BUILD
   COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_BINARY_DIR}/generated/build-stamp.txt
      $<TARGET_FILE_DIR:${engine}>/build-stamp.txt
   VERBATIM)
if (WIN32)
   set_target_properties(${engine} PROPERTIES PREFIX "")
   set(TRAINING_ENGINE ${engine})
   set(TRAINING_ENGINE_VARIANT ${variant})
   set(TRAINING_DESCRIPTION "Albireo-Training engine (${variant})")
   set(TRAINING_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
   configure_file(windows/engine.rc.in ${CMAKE_BINARY_DIR}/payload/${engine}.rc @ONLY)
   target_sources(${engine} PRIVATE ${CMAKE_BINARY_DIR}/payload/${engine}.rc)
   target_link_libraries(${engine} PRIVATE ws2_32 winmm)
   if (MSVC)
      # The libraries it imports come from its folder, where its runtime lies, and from System32 alone.
      target_link_options(${engine} PRIVATE /MANIFEST:NO /DEPENDENTLOADFLAG:0x900)
   endif()
else()
   find_package(Threads REQUIRED)
   target_link_libraries(${engine} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
   # The runtime of the device lies beside the engine, which finds it there and nowhere else, in the tree as installed.
   set_target_properties(${engine} PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "\$ORIGIN")
   # Every function the engine calls is in it, in the runtime of its device or in the libraries of the system.
   target_link_options(${engine} PRIVATE -Wl,--no-undefined -Wl,--exclude-libs,ALL)
endif()

# The runtime of the compiler, which the libraries of the device built with it load: its folder is found again at each
# configuration, since an update of Visual Studio replaces it, and the configuration stops when a library of it lacks.
set(compiler_runtime)
if (MSVC)
   set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
   set(CMAKE_INSTALL_UCRT_LIBRARIES FALSE)
   unset(MSVC_REDIST_DIR CACHE)
   include(InstallRequiredSystemLibraries)
   set(compiler_runtime ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS})
   foreach (required msvcp140.dll vcruntime140.dll vcruntime140_1.dll)
      set(found FALSE)
      foreach (library ${compiler_runtime})
         get_filename_component(name "${library}" NAME)
         string(TOLOWER "${name}" name)
         if (name STREQUAL required AND EXISTS "${library}")
            set(found TRUE)
         endif()
      endforeach()
      if (NOT found)
         message(FATAL_ERROR "${required}, of the runtime of the compiler that the device engines load, was not found "
            "in the redistributable files of Visual Studio (MSVC_REDIST_DIR: ${MSVC_REDIST_DIR}): repair the C++ "
            "workload of Visual Studio, or of its Build Tools")
      endif()
   endforeach()
endif()

# The first existing file of a list, copied into the licenses folder beside the engine under name.
function(training_runtime_license name)
   foreach (f ${ARGN})
      if (EXISTS "${f}")
         add_custom_command(TARGET ${engine} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${engine}>/licenses"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${f}" "$<TARGET_FILE_DIR:${engine}>/licenses/${name}"
            VERBATIM)
         return()
      endif()
   endforeach()
   message(FATAL_ERROR "No license file found for ${name} among ${ARGN}: the installer carries the license of each "
      "runtime it carries.")
endfunction()

# The folders the runtime comes from, the libraries it loads by name, those left out, and those loaded at their first
# call only, which the engine never makes (MSVC).
set(runtime_dirs)
set(runtime_extra)
set(runtime_exclude)
set(delayed)
if (variant STREQUAL "cuda")
   target_link_libraries(${engine} PRIVATE CUDA::cudart)
   # The folders of cuDNN, then those of the toolkit, which may carry another version of cuDNN whose libraries the
   # search must not take. cuDNN loads its parts by name, those of the tensor descriptors and of the elementary
   # operations being the ones that dlib calls for these models, copied from the folders of cuDNN alone.
   set(cudnn_dirs ${CUDAToolkit_BIN_DIR} ${CUDAToolkit_BIN_DIR}/x64)
   if (CUDNN_LIBRARY_PATH)
      get_filename_component(cudnn_lib_dir "${CUDNN_LIBRARY_PATH}" DIRECTORY)
      string(REGEX REPLACE "/lib(/|$)" "/bin\\1" cudnn_bin_dir "${cudnn_lib_dir}")
      get_filename_component(cudnn_bin_parent "${cudnn_bin_dir}" DIRECTORY)
      set(cudnn_dirs "${cudnn_bin_dir}" "${cudnn_bin_parent}")
   endif()
   set(runtime_dirs ${cudnn_dirs} ${CUDAToolkit_BIN_DIR} ${CUDAToolkit_BIN_DIR}/x64)
   list(REMOVE_DUPLICATES runtime_dirs)
   foreach (dir ${cudnn_dirs})
      list(APPEND runtime_extra "${dir}/cudnn_graph64_*.dll" "${dir}/cudnn_ops64_*.dll")
   endforeach()
   # dlib links the solvers of CUDA, which the training never calls (tt::inv alone does): loaded at their first call
   # only, they stay out of the installation. The random numbers of CUDA travel with the engine, which a network with
   # a layer of dropout calls at its construction, a failed delayed load ending the worker without an exception.
   if (MSVC)
      file(GLOB unused "${CUDAToolkit_BIN_DIR}/cusolver64_*.dll" "${CUDAToolkit_BIN_DIR}/x64/cusolver64_*.dll")
      foreach (library ${unused})
         get_filename_component(name "${library}" NAME)
         list(APPEND delayed "${name}")
         list(APPEND runtime_exclude "^${name}$")
      endforeach()
   endif()
   # The oldest cards the engine runs on, ten times the major version of the compute capability plus its minor one:
   # the lowest architecture of its kernels, raised to Turing when cuDNN is 9.11 or later, which left the older cards
   # (Maxwell, Pascal and Volta).
   set(min_cc 0)
   foreach (arch ${CMAKE_CUDA_ARCHITECTURES})
      set(cc 0)
      if (arch MATCHES "^([0-9]+)")
         set(cc ${CMAKE_MATCH_1})
      elseif (arch STREQUAL "all" OR arch STREQUAL "all-major")
         set(cc 50)
         if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13)
            set(cc 75)
         endif()
      endif()
      if (cc GREATER 0 AND (min_cc EQUAL 0 OR cc LESS min_cc))
         set(min_cc ${cc})
      endif()
   endforeach()
   set(cudnn_version "unknown")
   if (CUDNN_INCLUDE_PATH AND EXISTS "${CUDNN_INCLUDE_PATH}/cudnn_version.h")
      file(STRINGS "${CUDNN_INCLUDE_PATH}/cudnn_version.h" cudnn_defines REGEX "#define CUDNN_(MAJOR|MINOR) +[0-9]+")
      string(REGEX REPLACE ".*CUDNN_MAJOR +([0-9]+).*" "\\1" cudnn_major "${cudnn_defines}")
      string(REGEX REPLACE ".*CUDNN_MINOR +([0-9]+).*" "\\1" cudnn_minor "${cudnn_defines}")
      set(cudnn_version "${cudnn_major}.${cudnn_minor}")
      if (cudnn_version VERSION_GREATER_EQUAL 9.11 AND min_cc LESS 75)
         set(min_cc 75)
      endif()
   endif()
   if (min_cc EQUAL 0)
      set(min_cc 50)
   endif()
   target_compile_definitions(${engine} PRIVATE ALBIREO_TRAINING_CUDA_MIN_CC=${min_cc})
   math(EXPR cc_major "${min_cc} / 10")
   math(EXPR cc_minor "${min_cc} % 10")
   message(STATUS "Engine cuda: CUDA ${CUDAToolkit_VERSION}, cuDNN ${cudnn_version}, architectures "
      "${CMAKE_CUDA_ARCHITECTURES}, cards of compute capability ${cc_major}.${cc_minor} and later")
   if (min_cc GREATER 52)
      set(left_out "the GeForce GTX 900 series (Maxwell)")
      if (min_cc GREATER 61)
         set(left_out "the GeForce GTX 900 and 10 series (Maxwell, Pascal)")
      endif()
      message(WARNING "The engine cuda of this build leaves out ${left_out}: the GTX 900 series needs the "
         "architecture 50 or 52, the GTX 10 series 61, with CUDA 12 and cuDNN 9.10 or earlier, CUDA 13 compiling for "
         "Turing and later only (architectures ${CMAKE_CUDA_ARCHITECTURES}, cuDNN ${cudnn_version}).")
   endif()
   # nvcc warns that it will stop compiling for the cards before Turing.
   target_compile_options(dlib PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>)
   if (WIN32)
      training_runtime_license(cuda-eula.txt "${CUDAToolkit_BIN_DIR}/../EULA.txt"
         "${CUDAToolkit_BIN_DIR}/../../EULA.txt")
      training_runtime_license(cudnn-license.txt "${cudnn_bin_parent}/../LICENSE" "${cudnn_bin_parent}/../../LICENSE"
         "${cudnn_bin_dir}/../LICENSE" "${cudnn_bin_parent}/LICENSE")
   endif()
else()
   # The folder of the runtime of OpenVINO, which loads the plugins of the devices by their names: the package dlib
   # found (OpenVINO_DIR), whose targets the folder of dlib alone sees.
   find_package(OpenVINO QUIET COMPONENTS Runtime PATHS "${OpenVINO_DIR}" NO_DEFAULT_PATH)
   if (NOT TARGET openvino::runtime)
      message(FATAL_ERROR "The package of OpenVINO that dlib found (OpenVINO_DIR \"${OpenVINO_DIR}\") gives no "
         "runtime here.")
   endif()
   set(openvino_dir)
   foreach (cfg RELEASE RELWITHDEBINFO NOCONFIG)
      get_target_property(location openvino::runtime IMPORTED_LOCATION_${cfg})
      if (location AND NOT openvino_dir)
         get_filename_component(openvino_dir "${location}" DIRECTORY)
      endif()
   endforeach()
   if (NOT openvino_dir)
      message(FATAL_ERROR "The folder of the runtime of OpenVINO was not found (openvino::runtime of dlib): its "
         "libraries cannot join the engine.")
   endif()
   target_link_libraries(${engine} PRIVATE $<TARGET_LINKER_FILE:openvino::runtime>)
   set(runtime_dirs "${openvino_dir}")
   # TBB lies beside the libraries of OpenVINO in its package of Python, and in the folder 3rdparty of its archive.
   get_filename_component(tbb_dir "${openvino_dir}/../../../3rdparty/tbb/bin" ABSOLUTE)
   set(tbbbind_libraries)
   if (IS_DIRECTORY "${tbb_dir}")
      list(APPEND runtime_dirs "${tbb_dir}")
      file(GLOB tbbbind_libraries "${tbb_dir}/${CMAKE_SHARED_LIBRARY_PREFIX}tbbbind*${CMAKE_SHARED_LIBRARY_SUFFIX}")
      list(FILTER tbbbind_libraries EXCLUDE REGEX "_debug${CMAKE_SHARED_LIBRARY_SUFFIX}$")
   endif()
   # The plugins of the NPU, of the graphics processor and of the processor, which the tests take
   # (DLIB_NPU_DEVICE=CPU), then what the plugins load by name: the compiler of the NPU, its loader and the runtime of
   # its graphs, the library with which TBB reads the cores of a hybrid processor, and the table of the tuned kernels
   # of the graphics processor.
   foreach (device npu gpu cpu)
      list(APPEND runtime_extra
         "${openvino_dir}/${CMAKE_SHARED_LIBRARY_PREFIX}openvino_intel_${device}_plugin${CMAKE_SHARED_LIBRARY_SUFFIX}")
   endforeach()
   foreach (part npu_compiler npu_compiler_loader npu_vm_runtime)
      list(APPEND runtime_extra
         "${openvino_dir}/${CMAKE_SHARED_LIBRARY_PREFIX}openvino_intel_${part}${CMAKE_SHARED_LIBRARY_SUFFIX}")
   endforeach()
   file(GLOB package_tbbbind "${openvino_dir}/${CMAKE_SHARED_LIBRARY_PREFIX}tbbbind*${CMAKE_SHARED_LIBRARY_SUFFIX}*")
   list(FILTER package_tbbbind EXCLUDE REGEX "_debug")
   list(APPEND runtime_extra ${package_tbbbind} ${tbbbind_libraries} "${openvino_dir}/cache.json")
   # The license of the package of Python, or of the archive.
   file(GLOB openvino_licenses "${openvino_dir}/../../openvino-*.dist-info/licenses/LICENSE"
      "${openvino_dir}/../../openvino-*.dist-info/LICENSE" "${openvino_dir}/../../../../docs/licensing/LICENSE")
   training_runtime_license(openvino-license.txt ${openvino_licenses})
   # The notices of the programs of third parties the runtime carries (0.2.0): oneTBB, oneDNN and the runtime.
   foreach (notice onetbb_third-party-programs onednn_third-party-programs runtime-third-party-programs)
      file(GLOB notice_files "${openvino_dir}/../../openvino-*.dist-info/licenses/licensing/${notice}.txt"
         "${openvino_dir}/../../../../docs/licensing/${notice}.txt")
      training_runtime_license(openvino-${notice}.txt ${notice_files})
   endforeach()
endif()
foreach (name ${delayed})
   target_link_options(${engine} PRIVATE "/DELAYLOAD:${name}")
endforeach()
if (delayed)
   target_link_libraries(${engine} PRIVATE delayimp)
endif()
string(REPLACE ";" "|" dirs_arg "${runtime_dirs}")
string(REPLACE ";" "|" extra_arg "${runtime_extra};${compiler_runtime}")
string(REPLACE ";" "|" exclude_arg "${runtime_exclude}")
add_custom_command(TARGET ${engine} POST_BUILD
   COMMAND ${CMAKE_COMMAND} "-DENGINE=$<TARGET_FILE:${engine}>" "-DDEST=$<TARGET_FILE_DIR:${engine}>"
      "-DDIRS=${dirs_arg}" "-DEXTRA=${extra_arg}" "-DEXCLUDE=${exclude_arg}"
      -P ${TRAINING_ALBIREO_DIR}/cmake/runtime_dependencies.cmake
   VERBATIM)
