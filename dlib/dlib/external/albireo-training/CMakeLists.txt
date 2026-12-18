# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
#
# Albireo-Training: the federated and distributed training of language models on the idle time
# of Windows computers, built on dlib and on the shared code of Albireo.
#
#   cmake -S dlib/dlib/external/albireo-training -B build-training
#   cmake --build build-training --parallel
#   build-training/bin/test_core <scratch folder>
#   build-training/bin/test_round
#   build-training/bin/test_secagg
#   build-training/bin/test_resume
#   build-training/bin/test_checkpoint
#   build-training/bin/test_window_model
#   build-training/bin/test_window_bounds
#   build-training/bin/test_compute build-training/bin/albireo-training-worker <scratch folder>
#
# The core (core/) depends on no library of the system and is tested alone under Linux; the
# service and the programs of the computers use it as it is. The worker computes through an
# engine it loads at its start, a library built for the processors of its variant (core/engine_api.h).

cmake_minimum_required(VERSION 3.18)
project(albireo_training VERSION 0.19.0 LANGUAGES C CXX)

# The version of project() and those of common/version.h and of the manifests of the programs must agree: each
# delivery moves it (0.8.0 for the twenty-first, 0.9.0 for the twenty-second, 0.10.0 for the twenty-third, 0.11.0 for
# the twenty-fourth, 0.12.0 for the twenty-fifth, 0.13.0 for the twenty-sixth, 0.14.0 for the twenty-seventh, 0.15.0 for
# the twenty-eighth, 0.16.0 for the twenty-ninth, 0.17.0 for the thirtieth, 0.18.0 for the thirty-first, 0.19.0 for the
# thirty-second), so that the installer, the icon and the service name the one installed.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/common/version.h" version_lines REGEX "^#define ALBIREO_TRAINING_VERSION")
string(REGEX MATCH "#define ALBIREO_TRAINING_VERSION +\"([0-9.]+)\"" found "${version_lines}")
if (NOT CMAKE_MATCH_1 STREQUAL PROJECT_VERSION)
   message(FATAL_ERROR "the version differs between project() (${PROJECT_VERSION}) and common/version.h "
      "(${CMAKE_MATCH_1})")
endif()
foreach (part MAJOR MINOR PATCH)
   string(REGEX MATCH "#define ALBIREO_TRAINING_VERSION_${part} +([0-9]+)" found "${version_lines}")
   if (NOT CMAKE_MATCH_1 STREQUAL PROJECT_VERSION_${part})
      message(FATAL_ERROR "ALBIREO_TRAINING_VERSION_${part} of common/version.h (${CMAKE_MATCH_1}) is not the one of "
         "project() (${PROJECT_VERSION_${part}})")
   endif()
endforeach()
string(REPLACE "." "\\." version_pattern "${PROJECT_VERSION}")
foreach (program program setup tray)
   file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/windows/${program}.manifest" identity REGEX "<assemblyIdentity ")
   if (NOT identity MATCHES "version=\"${version_pattern}\\.0\"")
      message(FATAL_ERROR "windows/${program}.manifest does not carry the version ${PROJECT_VERSION}.0 of project()")
   endif()
endforeach()

option(ALBIREO_TRAINING_TESTS "Build the test programs" ON)
# The engines of the devices (D17) are built in trees of their own, dlib being configured for one device per tree:
#    cmake -S <component> -B build-training-cuda -DALBIREO_TRAINING_ENGINE_CUDA=ON
#       -DALBIREO_TRAINING_PROGRAMS_TREE=<tree of the programs>
#    cmake -S <component> -B build-training-ov -DALBIREO_TRAINING_ENGINE_OPENVINO=ON -DOpenVINO_DIR=<cmake folder>
#       -DALBIREO_TRAINING_PROGRAMS_TREE=<tree of the programs>
# Such a tree builds its engine alone (cmake/device_engine.cmake), of the build of the tree of the programs, whose
# configuration it reads, in bin/engines/<variant> with the runtime of its device; the tree of the programs takes the
# engines of the trees ALBIREO_TRAINING_DEVICE_TREES lists beside its programs and into its installer.
option(ALBIREO_TRAINING_ENGINE_CUDA "Build the engine of the graphics processors of NVIDIA alone (CUDA)" OFF)
option(ALBIREO_TRAINING_ENGINE_OPENVINO "Build the engine of the NPU and graphics processors of Intel alone (OpenVINO)"
   OFF)
set(ALBIREO_TRAINING_PROGRAMS_TREE "" CACHE PATH "The build tree of the programs, whose build a device engine takes")
set(ALBIREO_TRAINING_DEVICE_TREES "" CACHE STRING
   "The build trees of the device engines, whose engines join the programs and the installer")
set(TRAINING_DEVICE_TREE OFF)
if (ALBIREO_TRAINING_ENGINE_CUDA AND ALBIREO_TRAINING_ENGINE_OPENVINO)
   message(FATAL_ERROR "The engines cuda and openvino need two build trees: dlib is configured for one device.")
endif()
if (ALBIREO_TRAINING_ENGINE_CUDA OR ALBIREO_TRAINING_ENGINE_OPENVINO)
   set(TRAINING_DEVICE_TREE ON)
   if (NOT EXISTS "${ALBIREO_TRAINING_PROGRAMS_TREE}/generated/training-build.cmake")
      message(FATAL_ERROR "A tree of a device engine builds the engine of the build of the programs: configure the "
         "tree of the programs first, then name its folder with -DALBIREO_TRAINING_PROGRAMS_TREE "
         "(\"${ALBIREO_TRAINING_PROGRAMS_TREE}\" holds no generated/training-build.cmake).")
   endif()
   if (ALBIREO_TRAINING_DEVICE_TREES)
      message(FATAL_ERROR "ALBIREO_TRAINING_DEVICE_TREES belongs to the tree of the programs, not to a tree of a "
         "device engine.")
   endif()
endif()

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
   set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if (POLICY CMP0091)
   cmake_policy(SET CMP0091 NEW)
endif()
# The programs and the engines carry their runtime of C++. The engine openvino is the exception: it shares objects of
# C++ with the runtime of OpenVINO, built with the shared runtime of a release, and takes the same in every
# configuration, which its folder then receives.
if (ALBIREO_TRAINING_ENGINE_OPENVINO)
   set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
else()
   set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
if (MSVC)
   foreach (option /utf-8 /bigobj /W3 /permissive-)
      add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:${option}>)
   endforeach()
   add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
elseif (MINGW)
   add_link_options(-static -static-libgcc -static-libstdc++)
   add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if (WIN32)
   add_compile_definitions(UNICODE _UNICODE _WIN32_WINNT=0x0A00)
endif()

get_filename_component(TRAINING_DLIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
get_filename_component(TRAINING_INCLUDE_DIR "${TRAINING_DLIB_DIR}/.." ABSOLUTE)
set(TRAINING_ALBIREO_DIR ${TRAINING_DLIB_DIR}/external/albireo)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# The engines of the worker outside Windows, beside it as their libraries are under Windows.
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
foreach (cfg ${CMAKE_CONFIGURATION_TYPES})
   string(TOUPPER ${cfg} CFG)
   set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CFG} ${CMAKE_BINARY_DIR}/bin)
   set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CFG} ${CMAKE_BINARY_DIR}/bin)
endforeach()

# dlib on the processor: the core computes the rounds with the code of dlib/dnn.
set(DLIB_NO_GUI_SUPPORT ON CACHE BOOL "" FORCE)
# dlib computes on the processor in the tree of the programs, on the device of the engine in a tree of a device
# engine, whose copy of dlib is compiled for the processors of cpu-avx2 (cmake/device_engine.cmake).
set(DLIB_USE_CUDA ${ALBIREO_TRAINING_ENGINE_CUDA} CACHE BOOL "" FORCE)
set(DLIB_USE_NPU ${ALBIREO_TRAINING_ENGINE_OPENVINO} CACHE BOOL "" FORCE)
if (ALBIREO_TRAINING_ENGINE_CUDA)
   set(DLIB_BACKENDS "CPU/CUDA" CACHE STRING "" FORCE)
elseif (ALBIREO_TRAINING_ENGINE_OPENVINO)
   set(DLIB_BACKENDS "CPU/NPU" CACHE STRING "" FORCE)
else()
   set(DLIB_BACKENDS "CPU" CACHE STRING "" FORCE)
endif()
if (TRAINING_DEVICE_TREE)
   set(USE_AVX2_INSTRUCTIONS ON CACHE BOOL "" FORCE)
endif()
if (ALBIREO_TRAINING_ENGINE_CUDA AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
   # The machine code of the cards of desktops and laptops from the GeForce GTX 900 series on (Maxwell 5.0, Pascal
   # 6.1, Volta 7.0, Turing 7.5, Ampere 8.6, Ada 8.9, Blackwell 12.0) and the intermediate code of the newest one,
   # which the driver compiles for the cards that follow, as the engine cuda of Albireo. CUDA 13 compiles for Turing
   # and later only, and cuDNN 9.11 and later runs on them only (cmake/device_engine.cmake).
   find_package(CUDAToolkit)
   if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13)
      set(CMAKE_CUDA_ARCHITECTURES 75-real 86-real 89-real 120-real 120-virtual)
   elseif (CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
      set(CMAKE_CUDA_ARCHITECTURES 50-real 61-real 70-real 75-real 86-real 89-real 120-real 120-virtual)
   else()
      set(CMAKE_CUDA_ARCHITECTURES 50-real 61-real 70-real 75-real 86-real 89-real 89-virtual)
   endif()
endif()
set(DLIB_USE_BLAS OFF CACHE BOOL "" FORCE)
set(DLIB_USE_LAPACK OFF CACHE BOOL "" FORCE)
set(DLIB_JPEG_SUPPORT OFF CACHE BOOL "" FORCE)
set(DLIB_PNG_SUPPORT OFF CACHE BOOL "" FORCE)
set(DLIB_LINK_WITH_SQLITE3 OFF CACHE BOOL "" FORCE)
set(DLIB_USE_FFMPEG OFF CACHE BOOL "" FORCE)
set(DLIB_JXL_SUPPORT OFF CACHE BOOL "" FORCE)
set(DLIB_WEBP_SUPPORT OFF CACHE BOOL "" FORCE)
set(DLIB_GIF_SUPPORT OFF CACHE BOOL "" FORCE)
set(DLIB_USE_MKL_FFT OFF CACHE BOOL "" FORCE)
add_compile_definitions(DLIB_NO_ABORT_ON_2ND_FATAL_ERROR)
add_subdirectory(${TRAINING_DLIB_DIR} dlib_build EXCLUDE_FROM_ALL)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
   set(TRAINING_WARNINGS -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
endif()
# Under Visual Studio every target takes /W3 and /permissive- from the options above, the level Albireo
# builds at, so TRAINING_WARNINGS stays empty there.

# SQLite of dlib/external, compiled into the programs.
add_library(training_sqlite STATIC ${TRAINING_DLIB_DIR}/external/sqlite/sqlite3.c)
target_include_directories(training_sqlite PUBLIC ${TRAINING_DLIB_DIR}/external/sqlite)
target_compile_definitions(training_sqlite PRIVATE SQLITE_THREADSAFE=1 SQLITE_DQS=0 SQLITE_DEFAULT_MEMSTATUS=0
   SQLITE_DEFAULT_WAL_SYNCHRONOUS=1 SQLITE_LIKE_DOESNT_MATCH_BLOBS SQLITE_TEMP_STORE=2 SQLITE_SECURE_DELETE
   SQLITE_ENABLE_API_ARMOR SQLITE_OMIT_LOAD_EXTENSION)
if (NOT WIN32)
   target_link_libraries(training_sqlite PUBLIC ${CMAKE_DL_LIBS} m)
endif()

# The code of Albireo the component shares: files, folders and processes in UTF-8, the journal of
# operation, SHA-256, base64 and the signatures of the feeds (Mbed TLS through dlib::httplib).
add_library(training_albireo_shared STATIC ${TRAINING_ALBIREO_DIR}/common/log.cpp
   ${TRAINING_ALBIREO_DIR}/common/platform.cpp ${TRAINING_ALBIREO_DIR}/host/crypto.cpp)
target_include_directories(training_albireo_shared PUBLIC ${TRAINING_INCLUDE_DIR})
target_link_libraries(training_albireo_shared PUBLIC dlib::httplib)
if (WIN32)
   target_link_libraries(training_albireo_shared PUBLIC shell32 ole32 bcrypt advapi32)
   if (MINGW)
      # Mbed TLS takes its mutexes from the POSIX threads of MinGW.
      target_link_libraries(training_albireo_shared PUBLIC pthread)
   endif()
else()
   find_package(Threads REQUIRED)
   target_link_libraries(training_albireo_shared PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

# The core: policy, journal, workspace, messages, objects and keys; then the rounds on dlib.
add_library(training_core STATIC core/schema.cpp core/policy.cpp core/keys.cpp core/wire.cpp core/journal.cpp
   core/workspace.cpp core/protection.cpp core/inventory.cpp core/grant.cpp core/identity.cpp core/secagg.cpp
   core/datasets.cpp)
target_include_directories(training_core PUBLIC ${TRAINING_INCLUDE_DIR})
target_link_libraries(training_core PUBLIC training_albireo_shared training_sqlite)
target_compile_options(training_core PRIVATE ${TRAINING_WARNINGS})

# The sources of every engine of the worker (core/engine_api.h), dlib aside.
set(TRAINING_ENGINE_CORE_SOURCES core/engine_api.cpp core/compute.cpp core/model.cpp core/model_cygnus_s.cpp
   core/model_cygnus_test.cpp core/adapters.cpp core/round.cpp core/round_checkpoint.cpp core/token_corpus.cpp)

# A tree of a device engine builds that engine alone.
if (TRAINING_DEVICE_TREE)
   include(cmake/device_engine.cmake)
   return()
endif()

# Cygnus-M takes several gigabytes of memory to compile; the option leaves it out on a small machine.
option(ALBIREO_TRAINING_CYGNUS_M "Compile the architecture Cygnus-M into the component" ON)
add_library(training_round STATIC core/round.cpp core/round_checkpoint.cpp core/model.cpp core/model_cygnus_s.cpp
   core/model_cygnus_test.cpp core/adapters.cpp core/compute.cpp core/session_runner.cpp core/token_corpus.cpp)
if (ALBIREO_TRAINING_CYGNUS_M)
   target_sources(training_round PRIVATE core/model_cygnus_m.cpp)
else()
   target_compile_definitions(training_round PUBLIC ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
endif()
target_link_libraries(training_round PUBLIC training_core dlib::dlib)
target_compile_options(training_round PRIVATE ${TRAINING_WARNINGS})

# The corpus of a student: the readers of documents of dlib, its filters and its sealed files; the dialogues
# that the generative models of Albireo write for the distillation of a master.
add_library(training_collect STATIC core/corpus.cpp core/distillation.cpp)
target_link_libraries(training_collect PUBLIC training_core dlib::dlib)
target_compile_options(training_collect PRIVATE ${TRAINING_WARNINGS})

# What the window of the component and the icon of the zone of notification show and send, from the answers of the
# service: their texts in five languages (windows/texts.inc), the sections, pages, cards, rows and actions of the
# window, the JSON of its layout and of its state that its page script renders, and the requests of its actions.
# Portable, tested on every system, and free of any window.
add_library(training_window_model STATIC windows/model/icon_view.cpp windows/model/texts.cpp
   windows/model/layout.cpp windows/model/requests.cpp windows/model/sentences.cpp windows/model/lists.cpp
   windows/model/view.cpp)
target_include_directories(training_window_model PUBLIC ${TRAINING_INCLUDE_DIR})
target_compile_options(training_window_model PRIVATE ${TRAINING_WARNINGS})

# The build of the worker and of its engines, new at each configuration of the build tree: the worker loads only an
# engine of its own build, never one that another installation or another build left beside it
# (core/engine_loader.cpp).
string(TIMESTAMP ALBIREO_TRAINING_BUILD_TIME "%Y%m%d%H%M%S" UTC)
string(RANDOM LENGTH 8 ALPHABET "0123456789abcdef" ALBIREO_TRAINING_BUILD_RANDOM)
set(ALBIREO_TRAINING_BUILD_STAMP "${ALBIREO_TRAINING_BUILD_TIME}-${ALBIREO_TRAINING_BUILD_RANDOM}")
configure_file(cmake/build_stamp.h.in ${CMAKE_BINARY_DIR}/generated/training_build_stamp.h @ONLY)
# What a tree of a device engine takes from this one: the version, the build and whether the engines hold Cygnus-M.
file(WRITE ${CMAKE_BINARY_DIR}/generated/training-build.cmake.new
   "set(TRAINING_PROGRAMS_VERSION \"${PROJECT_VERSION}\")\n"
   "set(TRAINING_PROGRAMS_STAMP \"${ALBIREO_TRAINING_BUILD_STAMP}\")\n"
   "set(TRAINING_PROGRAMS_CYGNUS_M ${ALBIREO_TRAINING_CYGNUS_M})\n")
configure_file(${CMAKE_BINARY_DIR}/generated/training-build.cmake.new ${CMAKE_BINARY_DIR}/generated/training-build.cmake
   COPYONLY)

# The programs: the collector and the worker on every system, the service, the icon with its window and the installer
# on Windows, whose payload is a ZIP of the four programs, the engines of the worker, the loader of WebView2 and the
# page of the window, held as a resource.
add_library(training_programs STATIC core/channel.cpp core/collector.cpp core/probe.cpp core/feed.cpp
   core/engine_loader.cpp)
target_link_libraries(training_programs PUBLIC training_collect)

# The public key of the update feed, which tools/publish_training.py --create-key writes once, beside the
# private key that the publisher keeps outside the repository (README.md, Publishing a version): without
# it, the programs install no update.
set(ALBIREO_TRAINING_FEED_PUBLIC_KEY_FILE "${CMAKE_CURRENT_SOURCE_DIR}/resources/feed-public-key.pem" CACHE
   FILEPATH "Public key (PEM) of the update feed")
set(ALBIREO_TRAINING_FEED_PUBLIC_KEY_TEXT "")
set(feed_key_digest "none")
if (EXISTS "${ALBIREO_TRAINING_FEED_PUBLIC_KEY_FILE}")
   set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ALBIREO_TRAINING_FEED_PUBLIC_KEY_FILE}")
   file(STRINGS "${ALBIREO_TRAINING_FEED_PUBLIC_KEY_FILE}" feed_key_lines)
   # One public key of P-256 alone, in PEM: one armour of a public key around the base64 of its 91 bytes, which begin
   # with the identifiers of P-256. A private key, two keys or anything else stops the configuration, since the
   # programs and their installer carry the key to every computer.
   set(feed_key_body "")
   set(feed_key_pem "")
   set(feed_key_armours 0)
   foreach (line ${feed_key_lines})
      if (line STREQUAL "-----BEGIN PUBLIC KEY-----" OR line STREQUAL "-----END PUBLIC KEY-----")
         math(EXPR feed_key_armours "${feed_key_armours} + 1")
      elseif (line MATCHES "^[A-Za-z0-9+/=]+$")
         string(APPEND feed_key_body "${line}")
      else()
         set(feed_key_armours 99)
      endif()
      string(APPEND ALBIREO_TRAINING_FEED_PUBLIC_KEY_TEXT "${line}\\n")
      string(APPEND feed_key_pem "${line}\n")
   endforeach()
   list(LENGTH feed_key_lines feed_key_count)
   if (feed_key_count GREATER 2)
      list(GET feed_key_lines 0 feed_key_first)
      list(GET feed_key_lines -1 feed_key_last)
   endif()
   string(LENGTH "${feed_key_body}" feed_key_length)
   if (NOT feed_key_armours EQUAL 2 OR NOT feed_key_first STREQUAL "-----BEGIN PUBLIC KEY-----" OR
       NOT feed_key_last STREQUAL "-----END PUBLIC KEY-----" OR NOT feed_key_length EQUAL 124 OR
       NOT feed_key_body MATCHES "^MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE")
      message(FATAL_ERROR "${ALBIREO_TRAINING_FEED_PUBLIC_KEY_FILE} is not one public key of P-256 in PEM alone")
   endif()
   # The digest of the key as the programs embed it, its lines ended by LF whatever the checkout wrote.
   string(SHA256 feed_key_digest "${feed_key_pem}")
   message(STATUS "Update feed: public key read from ${ALBIREO_TRAINING_FEED_PUBLIC_KEY_FILE}")
else()
   message(STATUS "Update feed: no public key at ${ALBIREO_TRAINING_FEED_PUBLIC_KEY_FILE}, the programs install "
      "no update")
endif()
configure_file(cmake/feed_public_key.h.in ${CMAKE_BINARY_DIR}/generated/training_feed_public_key.h @ONLY)
# The SHA-256 of the key the programs embed, beside them, which tools/publish_training.py compares with the public
# key of the sources before it publishes an installer.
file(WRITE ${CMAKE_BINARY_DIR}/bin/albireo-training-feed-key.sha256 "${feed_key_digest}\n")
target_include_directories(training_programs PRIVATE ${CMAKE_BINARY_DIR}/generated)

# The signatures of the update feed, made by the publisher (tools/publish_training.py): the program of
# Albireo, which the component uses with a key pair of its own (decision D8).
add_executable(albireo-sign ${TRAINING_ALBIREO_DIR}/tools/albireo_sign.cpp)
target_link_libraries(albireo-sign PRIVATE training_albireo_shared)
target_compile_options(albireo-sign PRIVATE ${TRAINING_WARNINGS})

# The relay of the website as the engines reach it, through the downloads of Albireo.
add_library(training_net STATIC core/http_relay.cpp core/pseudonymize.cpp core/checkpoint_store.cpp
   core/student_corpus.cpp core/student_generation.cpp core/training_host.cpp
   ${TRAINING_ALBIREO_DIR}/host/http_fetch.cpp
   ${TRAINING_ALBIREO_DIR}/host/pseudonyms.cpp ${TRAINING_ALBIREO_DIR}/host/certificates.cpp)
target_link_libraries(training_net PUBLIC training_round training_collect dlib::httplib)
if (WIN32)
   target_link_libraries(training_net PUBLIC winhttp ws2_32)
endif()
target_compile_options(training_programs PRIVATE ${TRAINING_WARNINGS})
# The grants of the operator of the relay, which the operator issues for the masters (core/grant.h).
add_executable(albireo-training-grant tools/grant.cpp)
target_link_libraries(albireo-training-grant PRIVATE training_core)
target_compile_options(albireo-training-grant PRIVATE ${TRAINING_WARNINGS})
add_executable(albireo-training-collector host/collector.cpp)
target_link_libraries(albireo-training-collector PRIVATE training_programs)
target_compile_options(albireo-training-collector PRIVATE ${TRAINING_WARNINGS})
add_executable(albireo-training-worker host/worker.cpp)
target_link_libraries(albireo-training-worker PRIVATE training_programs)
target_compile_options(albireo-training-worker PRIVATE ${TRAINING_WARNINGS})

# The engines of the worker (core/engine_api.h): the computation of the sessions, with dlib compiled from its sources
# (dlib/all/source.cpp) for the processors of each variant, "cpu" for every x64 processor with SSE2 and "cpu-avx2" for
# those with AVX2, FMA and F16C and the instructions that go with them (processor_runs() of core/engine_loader.h),
# whose matrix products are those of dlib/cuda/avx2_dlib.h (DLIB_AVX2_GEMM). The worker loads one of them at its
# start. One engine compiles after the other, after the computation of the service: a model of Cygnus-M takes
# gigabytes of memory to compile.
set(TRAINING_ENGINE_SOURCES ${TRAINING_ENGINE_CORE_SOURCES} ${TRAINING_DLIB_DIR}/all/source.cpp)
if (ALBIREO_TRAINING_CYGNUS_M)
   list(APPEND TRAINING_ENGINE_SOURCES core/model_cygnus_m.cpp)
endif()
# The sources of dlib keep the warnings of their own build.
if (MSVC)
   set_source_files_properties(${TRAINING_DLIB_DIR}/all/source.cpp PROPERTIES COMPILE_OPTIONS "/W0")
else()
   set_source_files_properties(${TRAINING_DLIB_DIR}/all/source.cpp PROPERTIES COMPILE_OPTIONS "-w")
endif()
if (MSVC)
   set(TRAINING_ISA_cpu-avx2 /arch:AVX2)
elseif (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
   set(TRAINING_ISA_cpu-avx2 -mavx2 -mfma -mf16c)
endif()
set(TRAINING_ENGINES)
set(previous_engine training_round)
foreach (variant cpu cpu-avx2)
   set(engine albireo-training-engine-${variant})
   add_library(${engine} SHARED ${TRAINING_ENGINE_SOURCES})
   target_include_directories(${engine} PRIVATE ${TRAINING_INCLUDE_DIR} ${CMAKE_BINARY_DIR}/generated)
   target_compile_definitions(${engine} PRIVATE ALBIREO_TRAINING_ENGINE_BUILD
      "ALBIREO_TRAINING_ENGINE_VARIANT=\"${variant}\"" DLIB_NO_GUI_SUPPORT DLIB_AVX2_GEMM)
   if (NOT ALBIREO_TRAINING_CYGNUS_M)
      target_compile_definitions(${engine} PRIVATE ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
   endif()
   target_compile_options(${engine} PRIVATE ${TRAINING_ISA_${variant}} ${TRAINING_WARNINGS})
   target_link_libraries(${engine} PRIVATE training_core)
   set_target_properties(${engine} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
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
         # The libraries it imports come from System32 alone when it is loaded without folders of its own; the worker
         # names its folder and System32 (core/engine_loader.cpp).
         target_link_options(${engine} PRIVATE /MANIFEST:NO /DEPENDENTLOADFLAG:0x800)
      endif()
   else()
      find_package(Threads REQUIRED)
      target_link_libraries(${engine} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
      # Every function an engine calls is in it or in the libraries of the system: the worker loads it at once. The
      # functions of the static libraries it takes stay its own, as under Windows: it exports those of engine_api.h.
      target_link_options(${engine} PRIVATE -Wl,--no-undefined -Wl,--exclude-libs,ALL)
   endif()
   add_dependencies(${engine} ${previous_engine})
   set(previous_engine ${engine})
   list(APPEND TRAINING_ENGINES ${engine})
endforeach()
add_dependencies(albireo-training-worker ${TRAINING_ENGINES})
# The engines of the trees of the device engines beside the programs, in bin/engines/<variant>, of this build alone
# (cmake/device_engines.cmake), at every build.
set(TRAINING_DEVICE_ENGINES)
if (ALBIREO_TRAINING_DEVICE_TREES)
   string(REPLACE ";" "|" trees_arg "${ALBIREO_TRAINING_DEVICE_TREES}")
   add_custom_target(training-device-engines ALL
      COMMAND ${CMAKE_COMMAND} "-DTREES=${trees_arg}" "-DBIN=$<TARGET_FILE_DIR:albireo-training-worker>"
         "-DSTAMP=${ALBIREO_TRAINING_BUILD_STAMP}" -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/device_engines.cmake
      VERBATIM)
   set(TRAINING_DEVICE_ENGINES training-device-engines)
endif()
if (WIN32)
   target_link_libraries(training_programs PUBLIC ws2_32)
   add_library(training_windows STATIC windows/confine.cpp windows/sensors.cpp)
   target_link_libraries(training_windows PUBLIC training_core fwpuclnt wtsapi32 userenv pdh ole32 advapi32)
   target_compile_options(training_windows PRIVATE ${TRAINING_WARNINGS})
   add_executable(albireo-training-service host/service.cpp host/updater.cpp host/albireo_request.cpp
      ${TRAINING_ALBIREO_DIR}/windows/service_client.cpp)
   target_link_libraries(albireo-training-service PRIVATE training_net training_programs training_windows
      dlib::httplib crypt32)
   set(TRAINING_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
   # The version resource of the programs without a window, which Windows shows in their properties.
   set(TRAINING_DESCRIPTION_service "Albireo-Training service")
   set(TRAINING_DESCRIPTION_worker "Albireo-Training worker")
   set(TRAINING_DESCRIPTION_collector "Albireo-Training collector")
   foreach (program service worker collector)
      set(TRAINING_PROGRAM albireo-training-${program})
      set(TRAINING_DESCRIPTION ${TRAINING_DESCRIPTION_${program}})
      if ("${TRAINING_DESCRIPTION}" STREQUAL "")
         message(FATAL_ERROR "the program ${program} has no TRAINING_DESCRIPTION_${program}: Windows would show no "
            "description of it")
      endif()
      configure_file(windows/program.rc.in ${CMAKE_BINARY_DIR}/payload/${program}.rc @ONLY)
      target_sources(albireo-training-${program} PRIVATE ${CMAKE_BINARY_DIR}/payload/${program}.rc)
   endforeach()
   configure_file(windows/tray.rc.in ${CMAKE_BINARY_DIR}/payload/tray.rc @ONLY)
   # The icon, its agent and the window of the component, which hosts its page (windows/web) in WebView2: the header
   # of its SDK, and its loader beside the program (cmake/webview2.cmake).
   include(cmake/webview2.cmake)
   add_executable(albireo-training WIN32 windows/tray.cpp windows/window_host.cpp ${CMAKE_BINARY_DIR}/payload/tray.rc)
   target_include_directories(albireo-training PRIVATE ${TRAINING_WEBVIEW2_INCLUDE})
   target_link_libraries(albireo-training PRIVATE training_programs training_window_model ole32 oleaut32 shell32 uuid
      advapi32 gdi32 dwmapi)
   target_compile_options(albireo-training PRIVATE ${TRAINING_WARNINGS})
   if (MINGW)
      # The header of WebView2 carries pragmas of MSVC alone.
      target_compile_options(albireo-training PRIVATE -Wno-unknown-pragmas)
   endif()
   add_custom_command(TARGET albireo-training POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TRAINING_WEBVIEW2_LOADER} $<TARGET_FILE_DIR:albireo-training>
      VERBATIM)
   # The page of the window beside the programs, copied again whole when one of its files changes, comes or goes: the
   # list of its files, written only when it changes, is an input of the copy.
   file(GLOB_RECURSE TRAINING_WEB_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/windows/web/*)
   string(REPLACE ";" "\n" TRAINING_WEB_LIST "${TRAINING_WEB_FILES}")
   file(WRITE ${CMAKE_BINARY_DIR}/payload/web-files.new "${TRAINING_WEB_LIST}\n")
   configure_file(${CMAKE_BINARY_DIR}/payload/web-files.new ${CMAKE_BINARY_DIR}/payload/web-files.txt COPYONLY)
   add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/payload/web.stamp
      COMMAND ${CMAKE_COMMAND} -E rm -rf $<TARGET_FILE_DIR:albireo-training>/web
      COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/windows/web
         $<TARGET_FILE_DIR:albireo-training>/web
      COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_BINARY_DIR}/payload/web.stamp
      DEPENDS ${TRAINING_WEB_FILES} ${CMAKE_BINARY_DIR}/payload/web-files.txt
      VERBATIM)
   add_custom_target(training-web ALL DEPENDS ${CMAKE_BINARY_DIR}/payload/web.stamp)
   if (MINGW)
      target_link_options(albireo-training-service PRIVATE -municode)
      target_link_options(albireo-training PRIVATE -municode)
   endif()
   # The payload (windows/payload.cmake): the four programs, the loader of WebView2, the page of the window and their
   # licenses, checked at every build and written only when its content changed.
   set(TRAINING_PAYLOAD ${CMAKE_BINARY_DIR}/payload/training-payload.zip)
   add_custom_target(training-payload
      COMMAND ${CMAKE_COMMAND} -DBIN=$<TARGET_FILE_DIR:albireo-training-service> -DPAYLOAD=${TRAINING_PAYLOAD}
         -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} -DDLIB=${TRAINING_DLIB_DIR} -DWEBVIEW2=${TRAINING_WEBVIEW2_DIR}
         -DWEBVIEW2_LOADER_SHA256=${TRAINING_WEBVIEW2_LOADER_SHA256} -DSTAMP=${ALBIREO_TRAINING_BUILD_STAMP}
         -P ${CMAKE_CURRENT_SOURCE_DIR}/windows/payload.cmake
      BYPRODUCTS ${TRAINING_PAYLOAD}
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/windows/payload.cmake
      VERBATIM)
   add_dependencies(training-payload albireo-training-service albireo-training-collector albireo-training-worker
      ${TRAINING_ENGINES} ${TRAINING_DEVICE_ENGINES} albireo-training training-web)
   configure_file(windows/setup.rc.in ${CMAKE_BINARY_DIR}/payload/setup.rc @ONLY)
   set_source_files_properties(${CMAKE_BINARY_DIR}/payload/setup.rc PROPERTIES OBJECT_DEPENDS ${TRAINING_PAYLOAD})
   # The wizard of the installer draws itself with the same layer of interface as the window.
   add_executable(albireo-training-setup WIN32 windows/setup.cpp windows/ui_language.cpp
      ${TRAINING_ALBIREO_DIR}/windows/ui.cpp ${CMAKE_BINARY_DIR}/payload/setup.rc)
   target_link_libraries(albireo-training-setup PRIVATE training_windows training_programs comctl32 windowscodecs
      shell32 ole32 oleaut32 uuid gdi32)
   target_compile_options(albireo-training-setup PRIVATE ${TRAINING_WARNINGS})
   add_dependencies(albireo-training-setup training-payload)
   if (MINGW)
      target_link_options(albireo-training-setup PRIVATE -municode)
   endif()
   if (MSVC)
      # The manifests are resources of the programs; the libraries they import come from System32 only.
      foreach (t albireo-training-service albireo-training-worker albireo-training-collector albireo-training
            albireo-training-setup)
         target_link_options(${t} PRIVATE /MANIFEST:NO /DEPENDENTLOADFLAG:0x800)
      endforeach()
   elseif (MINGW)
      # The installer runs elevated from any folder, a folder of downloads for instance, and the program of
      # the window may be started elevated from one too; the service, the worker and the collector run from the
      # folder of the programs. MinGW has no /DEPENDENTLOADFLAG: the libraries they import that Windows does not
      # load from System32 by itself are delay-loaded instead, at their first call, once SetDefaultDllDirectories()
      # limits the search to System32. The delay-import libraries are made from the import libraries of the
      # toolchain.
      set(delay_dir ${CMAKE_BINARY_DIR}/delay-import)
      file(MAKE_DIRECTORY ${delay_dir})
      set(delay_libraries)
      foreach (lib fwpuclnt userenv wtsapi32 bcrypt pdh crypt32 dwmapi winhttp)
         find_library(TRAINING_IMPORT_${lib} ${lib})
         if (NOT TRAINING_IMPORT_${lib} OR NOT CMAKE_DLLTOOL OR NOT CMAKE_NM)
            message(FATAL_ERROR "The delay-import library of ${lib} needs the import library, nm and dlltool of MinGW")
         endif()
         execute_process(COMMAND ${CMAKE_NM} -g --defined-only ${TRAINING_IMPORT_${lib}} OUTPUT_VARIABLE symbols)
         string(REGEX MATCHALL "__imp_[A-Za-z0-9_]+" imports "${symbols}")
         list(REMOVE_DUPLICATES imports)
         list(TRANSFORM imports REPLACE "^__imp_" "")
         list(JOIN imports "\n" exports)
         file(WRITE ${delay_dir}/${lib}.def "LIBRARY ${lib}.dll\nEXPORTS\n${exports}\n")
         add_custom_command(OUTPUT ${delay_dir}/lib${lib}.a
            COMMAND ${CMAKE_DLLTOOL} -d ${delay_dir}/${lib}.def -y ${delay_dir}/lib${lib}.a
            DEPENDS ${delay_dir}/${lib}.def
            COMMENT "Making the delay-import library of ${lib}.dll")
         list(APPEND delay_libraries ${delay_dir}/lib${lib}.a)
      endforeach()
      add_custom_target(training-delay-import DEPENDS ${delay_libraries})
      foreach (t albireo-training-setup albireo-training albireo-training-service albireo-training-worker
            albireo-training-collector)
         add_dependencies(${t} training-delay-import)
         target_link_directories(${t} BEFORE PRIVATE ${delay_dir})
         set_property(TARGET ${t} APPEND PROPERTY LINK_DEPENDS ${delay_libraries})
      endforeach()
   endif()
endif()

if (ALBIREO_TRAINING_TESTS)
   add_executable(test_core tests/test_core.cpp)
   target_link_libraries(test_core PRIVATE training_programs)
   target_compile_options(test_core PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_round tests/test_round.cpp)
   target_link_libraries(test_round PRIVATE training_round)
   target_compile_options(test_round PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_secagg tests/test_secagg.cpp)
   target_link_libraries(test_secagg PRIVATE training_round)
   target_compile_options(test_secagg PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_adapters tests/test_adapters.cpp)
   target_link_libraries(test_adapters PRIVATE training_round)
   target_compile_options(test_adapters PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_model tests/test_model.cpp)
   target_link_libraries(test_model PRIVATE training_round)
   target_compile_options(test_model PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_resume tests/test_resume.cpp)
   target_link_libraries(test_resume PRIVATE training_round)
   target_compile_options(test_resume PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_distillation tests/test_distillation.cpp)
   target_link_libraries(test_distillation PRIVATE training_collect)
   target_compile_options(test_distillation PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_checkpoint tests/test_checkpoint.cpp)
   target_link_libraries(test_checkpoint PRIVATE training_net)
   target_compile_options(test_checkpoint PRIVATE ${TRAINING_WARNINGS})

   if (NOT WIN32)
      # An engine of the tests whose every request fails as a device that failed (tests/stub_engine.cpp), under the name
      # of the engine openvino, in a folder of its own that test_compute copies.
      add_library(training_stub_engine SHARED tests/stub_engine.cpp)
      target_include_directories(training_stub_engine PRIVATE ${CMAKE_BINARY_DIR}/generated)
      target_compile_definitions(training_stub_engine PRIVATE ALBIREO_TRAINING_ENGINE_BUILD
         "ALBIREO_TRAINING_ENGINE_VARIANT=\"openvino\"")
      target_compile_options(training_stub_engine PRIVATE ${TRAINING_WARNINGS})
      set_target_properties(training_stub_engine PROPERTIES OUTPUT_NAME albireo-training-engine-openvino
         LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/stub CXX_VISIBILITY_PRESET hidden)
      # Starts the worker as a child process: test_compute <worker program>.
      add_executable(test_compute tests/test_compute.cpp)
      target_link_libraries(test_compute PRIVATE training_programs training_round training_net)
      target_compile_definitions(test_compute PRIVATE
         "TRAINING_STUB_ENGINE=\"$<TARGET_FILE:training_stub_engine>\"")
      add_dependencies(test_compute albireo-training-worker training_stub_engine)
      target_compile_options(test_compute PRIVATE ${TRAINING_WARNINGS})
   endif()

   # Needs a running relay: test_relay_round http://127.0.0.1:8099/api/training/v1/ (relay/tests/serve.sh).
   add_executable(test_relay_round tests/test_relay_round.cpp)
   target_link_libraries(test_relay_round PRIVATE training_net)
   target_compile_options(test_relay_round PRIVATE ${TRAINING_WARNINGS})

   if (NOT WIN32)
      # The roles of three computers through a running relay, their students computed by two workers:
      # test_host <address of the relay> <worker program> <scratch folder>.
      add_executable(test_host tests/test_host.cpp)
      target_link_libraries(test_host PRIVATE training_net training_programs)
      add_dependencies(test_host albireo-training-worker)
      target_compile_options(test_host PRIVATE ${TRAINING_WARNINGS})
   endif()

   # The corpora of Pseudalis, played by a server of the test; --installed for the Pseudalis of the computer.
   add_executable(test_pseudalis tests/test_pseudalis.cpp)
   target_link_libraries(test_pseudalis PRIVATE training_net)
   target_compile_options(test_pseudalis PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_window_model tests/test_window_model.cpp)
   target_link_libraries(test_window_model PRIVATE training_window_model)
   target_compile_options(test_window_model PRIVATE ${TRAINING_WARNINGS})
   # The guides of the page of the window against the validators of the service.
   add_executable(test_window_bounds tests/test_window_bounds.cpp)
   target_link_libraries(test_window_bounds PRIVATE training_window_model training_net)
   target_compile_options(test_window_bounds PRIVATE ${TRAINING_WARNINGS})
   if (WIN32)
      # The renames of an export through the handles of its files, as the service makes them, in a new folder within
      # the temporary folder of the account or within the folder given: test_rename [folder].
      add_executable(test_rename tests/test_rename.cpp)
      target_link_libraries(test_rename PRIVATE shell32)
      target_compile_options(test_rename PRIVATE ${TRAINING_WARNINGS})
   endif()
   add_executable(test_collect tests/test_collect.cpp)
   target_link_libraries(test_collect PRIVATE training_programs)
   add_dependencies(test_collect albireo-training-collector)
   target_compile_options(test_collect PRIVATE ${TRAINING_WARNINGS})
endif()
