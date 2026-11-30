# Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
# License: Boost Software License   See LICENSE.txt for the full license.
#
# Albireo-Training: the federated and distributed training of language models on the idle time
# of Windows computers, built on dlib and on the shared code of Albireo.
#
#   cmake -S dlib/dlib/external/albireo-training -B build-training
#   cmake --build build-training --parallel
#   build-training/bin/test_core <scratch folder>
#   build-training/bin/test_round
#   build-training/bin/test_resume
#   build-training/bin/test_checkpoint
#   build-training/bin/test_compute build-training/bin/albireo-training-worker
#
# The core (core/) depends on no library of the system and is tested alone under Linux; the
# service and the programs of the computers use it as it is.

cmake_minimum_required(VERSION 3.16)
project(albireo_training VERSION 0.1.0 LANGUAGES C CXX)

# The version of project() and the one of common/version.h must agree.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/common/version.h" version_lines REGEX "^#define ALBIREO_TRAINING_VERSION")
string(REGEX MATCH "#define ALBIREO_TRAINING_VERSION +\"([0-9.]+)\"" found "${version_lines}")
if (NOT CMAKE_MATCH_1 STREQUAL PROJECT_VERSION)
   message(FATAL_ERROR "the version differs between project() (${PROJECT_VERSION}) and common/version.h "
      "(${CMAKE_MATCH_1})")
endif()

option(ALBIREO_TRAINING_TESTS "Build the test programs" ON)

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
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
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
foreach (cfg ${CMAKE_CONFIGURATION_TYPES})
   string(TOUPPER ${cfg} CFG)
   set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CFG} ${CMAKE_BINARY_DIR}/bin)
endforeach()

# dlib on the processor: the core computes the rounds with the code of dlib/dnn.
set(DLIB_NO_GUI_SUPPORT ON CACHE BOOL "" FORCE)
set(DLIB_USE_CUDA OFF CACHE BOOL "" FORCE)
set(DLIB_USE_NPU OFF CACHE BOOL "" FORCE)
set(DLIB_BACKENDS "CPU" CACHE STRING "" FORCE)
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
   core/workspace.cpp core/protection.cpp core/inventory.cpp core/grant.cpp)
target_include_directories(training_core PUBLIC ${TRAINING_INCLUDE_DIR})
target_link_libraries(training_core PUBLIC training_albireo_shared training_sqlite)
target_compile_options(training_core PRIVATE ${TRAINING_WARNINGS})

# Cygnus-M takes several gigabytes of memory to compile; the option leaves it out on a small machine.
option(ALBIREO_TRAINING_CYGNUS_M "Compile the architecture Cygnus-M into the component" ON)
add_library(training_round STATIC core/round.cpp core/round_checkpoint.cpp core/model.cpp core/model_cygnus_s.cpp
   core/model_cygnus_test.cpp core/compute.cpp core/session_runner.cpp)
if (ALBIREO_TRAINING_CYGNUS_M)
   target_sources(training_round PRIVATE core/model_cygnus_m.cpp)
else()
   target_compile_definitions(training_round PUBLIC ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
endif()
target_link_libraries(training_round PUBLIC training_core dlib::dlib)
target_compile_options(training_round PRIVATE ${TRAINING_WARNINGS})

# The corpus of a student: the readers of documents of dlib, its filters and its sealed files.
add_library(training_collect STATIC core/corpus.cpp)
target_link_libraries(training_collect PUBLIC training_core dlib::dlib)
target_compile_options(training_collect PRIVATE ${TRAINING_WARNINGS})

# The programs: the collector and the worker on every system, the service, the icon and the
# installer on Windows, whose payload is a ZIP of the four programs held as a resource.
add_library(training_programs STATIC core/channel.cpp core/collector.cpp core/probe.cpp core/feed.cpp)
target_link_libraries(training_programs PUBLIC training_collect)

# The relay of the website as the engines reach it, through the downloads of Albireo.
add_library(training_net STATIC core/http_relay.cpp core/pseudonymize.cpp core/checkpoint_store.cpp
   core/student_corpus.cpp core/training_host.cpp ${TRAINING_ALBIREO_DIR}/host/http_fetch.cpp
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
target_link_libraries(albireo-training-worker PRIVATE training_programs training_round)
target_compile_options(albireo-training-worker PRIVATE ${TRAINING_WARNINGS})
if (WIN32)
   target_link_libraries(training_programs PUBLIC ws2_32)
   add_library(training_windows STATIC windows/confine.cpp windows/sensors.cpp)
   target_link_libraries(training_windows PUBLIC training_core fwpuclnt wtsapi32 userenv pdh ole32 advapi32)
   target_compile_options(training_windows PRIVATE ${TRAINING_WARNINGS})
   add_executable(albireo-training-service host/service.cpp ${TRAINING_ALBIREO_DIR}/windows/service_client.cpp)
   target_link_libraries(albireo-training-service PRIVATE training_net training_programs training_windows
      dlib::httplib crypt32)
   set(TRAINING_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
   configure_file(windows/tray.rc.in ${CMAKE_BINARY_DIR}/payload/tray.rc @ONLY)
   add_executable(albireo-training WIN32 windows/tray.cpp ${CMAKE_BINARY_DIR}/payload/tray.rc)
   target_link_libraries(albireo-training PRIVATE training_programs comctl32 shell32)
   if (MINGW)
      target_link_options(albireo-training-service PRIVATE -municode)
      target_link_options(albireo-training PRIVATE -municode)
   endif()
   set(TRAINING_PAYLOAD ${CMAKE_BINARY_DIR}/payload/training-payload.zip)
   add_custom_command(OUTPUT ${TRAINING_PAYLOAD}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/payload
      COMMAND ${CMAKE_COMMAND} -E chdir $<TARGET_FILE_DIR:albireo-training-service> ${CMAKE_COMMAND} -E tar cf
         ${TRAINING_PAYLOAD} --format=zip albireo-training-service.exe albireo-training-collector.exe
         albireo-training-worker.exe albireo-training.exe
      DEPENDS albireo-training-service albireo-training-collector albireo-training-worker albireo-training
      VERBATIM)
   configure_file(windows/setup.rc.in ${CMAKE_BINARY_DIR}/payload/setup.rc @ONLY)
   set_source_files_properties(${CMAKE_BINARY_DIR}/payload/setup.rc PROPERTIES OBJECT_DEPENDS ${TRAINING_PAYLOAD})
   add_executable(albireo-training-setup windows/setup.cpp ${CMAKE_BINARY_DIR}/payload/setup.rc)
   target_link_libraries(albireo-training-setup PRIVATE training_windows training_programs shell32 ole32)
   if (MINGW)
      target_link_options(albireo-training-setup PRIVATE -municode)
   endif()
   if (MSVC)
      # The manifests are resources of the programs; the libraries they import come from System32 only.
      foreach (t albireo-training-service albireo-training albireo-training-setup)
         target_link_options(${t} PRIVATE /MANIFEST:NO /DEPENDENTLOADFLAG:0x800)
      endforeach()
   elseif (MINGW)
      # The installer runs elevated from any folder, a folder of downloads for instance. MinGW has no
      # /DEPENDENTLOADFLAG: the libraries it imports that Windows does not load from System32 by itself
      # are delay-loaded instead, at their first call, once SetDefaultDllDirectories() limits the search
      # to System32. The delay-import libraries are made from the import libraries of the toolchain.
      set(delay_dir ${CMAKE_BINARY_DIR}/delay-import)
      file(MAKE_DIRECTORY ${delay_dir})
      set(delay_libraries)
      foreach (lib fwpuclnt userenv wtsapi32 bcrypt pdh crypt32)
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
      add_dependencies(albireo-training-setup training-delay-import)
      target_link_directories(albireo-training-setup BEFORE PRIVATE ${delay_dir})
      set_property(TARGET albireo-training-setup APPEND PROPERTY LINK_DEPENDS ${delay_libraries})
   endif()
endif()

if (ALBIREO_TRAINING_TESTS)
   add_executable(test_core tests/test_core.cpp)
   target_link_libraries(test_core PRIVATE training_programs)
   target_compile_options(test_core PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_round tests/test_round.cpp)
   target_link_libraries(test_round PRIVATE training_round)
   target_compile_options(test_round PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_model tests/test_model.cpp)
   target_link_libraries(test_model PRIVATE training_round)
   target_compile_options(test_model PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_resume tests/test_resume.cpp)
   target_link_libraries(test_resume PRIVATE training_round)
   target_compile_options(test_resume PRIVATE ${TRAINING_WARNINGS})

   add_executable(test_checkpoint tests/test_checkpoint.cpp)
   target_link_libraries(test_checkpoint PRIVATE training_net)
   target_compile_options(test_checkpoint PRIVATE ${TRAINING_WARNINGS})

   if (NOT WIN32)
      # Starts the worker as a child process: test_compute <worker program>.
      add_executable(test_compute tests/test_compute.cpp)
      target_link_libraries(test_compute PRIVATE training_programs training_round)
      add_dependencies(test_compute albireo-training-worker)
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

   add_executable(test_collect tests/test_collect.cpp)
   target_link_libraries(test_collect PRIVATE training_programs)
   add_dependencies(test_collect albireo-training-collector)
   target_compile_options(test_collect PRIVATE ${TRAINING_WARNINGS})
endif()
