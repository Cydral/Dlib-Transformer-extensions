# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
#
# The payload of the installer: a ZIP of the four programs of the component, of the two engines that the worker loads
# beside them, of the engines of the devices that the build took (engines/cuda, engines/openvino, with the runtime of
# their device, D17), of the loader of WebView2 that the window of the component loads beside them, and of the page of
# that window (web/). Every file the programs load at their
# start travels with them, so that the installed folder runs on a computer that holds nothing else of the component,
# the runtime of WebView2 that Windows carries aside. The licenses of the component and of the libraries its programs
# hold go with them under licenses/, as their terms ask: Mbed TLS (Apache 2.0), cpp-httplib (MIT) and the SDK of
# WebView2 (BSD) ask for their text beside the programs, dlib (Boost) and SQLite (public domain) are named as well,
# and so do the runtimes of the devices, whose licenses their engines bring in engines/<variant>/licenses.
#
#    cmake -DBIN=<folder of the programs> -DPAYLOAD=<ZIP to write> -DSOURCE=<folder of the component>
#          -DDLIB=<folder of dlib> -DWEBVIEW2=<folder of the verified files of the SDK of WebView2>
#          -DWEBVIEW2_LOADER_SHA256=<SHA-256 of its loader> -DSTAMP=<build of the programs> -P windows/payload.cmake
#
# The members follow the rule of common/payload.h, which the installer applies again: parts of letters, digits, ".",
# "_" and "-", separated by "/", neither starting nor ending with a dot, no device name of Windows, 200 characters at
# most. The ZIP is made again only when the names or the SHA-256 of its members changed (PAYLOAD.content), the times
# of the files aside, so that the installer is linked again only when the content of its payload changed.

cmake_minimum_required(VERSION 3.16)

foreach (v BIN PAYLOAD SOURCE DLIB WEBVIEW2 WEBVIEW2_LOADER_SHA256 STAMP)
   if (NOT DEFINED ${v} OR "${${v}}" STREQUAL "")
      message(FATAL_ERROR "payload.cmake needs -D${v}=...")
   endif()
endforeach()

set(members albireo-training-service.exe albireo-training-collector.exe albireo-training-worker.exe
   albireo-training-engine-cpu.dll albireo-training-engine-cpu-avx2.dll albireo-training.exe WebView2Loader.dll)
foreach (program ${members})
   if (NOT EXISTS "${BIN}/${program}")
      message(FATAL_ERROR "the payload needs ${BIN}/${program}")
   endif()
endforeach()

# The loader of WebView2 beside the programs is the one of the SDK, checked again before it goes into the installer.
file(SHA256 "${BIN}/WebView2Loader.dll" loader_digest)
if (NOT loader_digest STREQUAL WEBVIEW2_LOADER_SHA256)
   message(FATAL_ERROR "${BIN}/WebView2Loader.dll does not match the SHA-256 of the loader of the SDK "
      "(${loader_digest})")
endif()

# The page of the window, as the build copied it beside the programs: these files alone, which the installer requires
# as well (window_members of windows/setup.cpp). Another file in the folder of the page stops the build, so that the
# payload carries nothing that was not named.
set(web_files css/app.css img/mark.svg index.html js/app.js js/backdrop.js js/icons.js)
file(GLOB_RECURSE web_found LIST_DIRECTORIES false RELATIVE "${BIN}/web" "${BIN}/web/*")
foreach (file ${web_found})
   list(FIND web_files "${file}" known)
   if (known EQUAL -1)
      message(FATAL_ERROR "web/${file} is no file of the page: name it in windows/payload.cmake and in window_members "
         "of windows/setup.cpp, or remove it from windows/web")
   endif()
endforeach()
foreach (file ${web_files})
   if (NOT EXISTS "${BIN}/web/${file}")
      message(FATAL_ERROR "the payload needs ${BIN}/web/${file}")
   endif()
endforeach()
# A member of the payload under the rule of common/payload.h.
function(check_member member)
   string(LENGTH "${member}" length)
   if (length GREATER 200)
      message(FATAL_ERROR "the name of ${member} is longer than the 200 characters a payload takes")
   endif()
   string(REPLACE "/" ";" parts "${member}")
   foreach (part ${parts})
      string(TOUPPER "${part}" upper)
      string(REGEX REPLACE "\\..*$" "" base "${upper}")
      if (NOT part MATCHES "^[A-Za-z0-9_-]([A-Za-z0-9._-]*[A-Za-z0-9_-])?$" OR
          base MATCHES "^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$")
         message(FATAL_ERROR "${member} is no name of a payload (common/payload.h): rename it or leave it out")
      endif()
   endforeach()
endfunction()
foreach (file ${web_files})
   check_member("web/${file}")
   list(APPEND members "web/${file}")
endforeach()
list(LENGTH web_files web_count)
message(STATUS "Payload: the page of the window, ${web_count} files")

# The engines of the devices that the build brought beside the programs (cmake/device_engines.cmake), of this build
# alone, with the runtime of their device; the licenses of that runtime join those of the installation.
set(device_licenses)
foreach (variant cuda openvino)
   set(dir "${BIN}/engines/${variant}")
   if (NOT IS_DIRECTORY "${dir}")
      continue()
   endif()
   set(stamp "")
   if (EXISTS "${dir}/build-stamp.txt")
      file(READ "${dir}/build-stamp.txt" stamp)
      string(STRIP "${stamp}" stamp)
   endif()
   if (NOT stamp STREQUAL STAMP)
      message(FATAL_ERROR "${dir} holds an engine of the build ${stamp}, these programs of ${STAMP}: build its tree "
         "again, then this one")
   endif()
   set(name albireo-training-engine-${variant}.dll)
   if (NOT EXISTS "${dir}/${name}")
      message(FATAL_ERROR "the payload needs ${dir}/${name}")
   endif()
   file(GLOB_RECURSE files LIST_DIRECTORIES false RELATIVE "${BIN}" "${dir}/*")
   set(count 0)
   foreach (file ${files})
      if (file STREQUAL "engines/${variant}/build-stamp.txt" OR file MATCHES "^engines/${variant}/licenses/")
         continue()
      endif()
      check_member("${file}")
      list(APPEND members "${file}")
      math(EXPR count "${count} + 1")
   endforeach()
   file(GLOB licenses LIST_DIRECTORIES false "${dir}/licenses/*")
   if (NOT licenses)
      message(FATAL_ERROR "${dir}/licenses holds no license of the runtime of the engine ${variant}")
   endif()
   list(APPEND device_licenses ${licenses})
   message(STATUS "Payload: the engine ${variant} and the runtime of its device, ${count} files")
endforeach()

# The licenses, copied in BIN/licenses, which the ZIP takes from there as the programs.
set(license_names albireo-training dlib mbedtls cpp-httplib sqlite webview2)
set(license_files "${SOURCE}/resources/license.txt" "${DLIB}/LICENSE.txt" "${DLIB}/external/mbedtls/LICENSE"
   "${DLIB}/external/httplib/LICENSE" "${DLIB}/external/sqlite/README.txt" "${WEBVIEW2}/LICENSE.txt")
file(MAKE_DIRECTORY "${BIN}/licenses")
list(LENGTH license_names license_count)
math(EXPR last "${license_count} - 1")
set(license_members)
foreach (text ${device_licenses})
   get_filename_component(name "${text}" NAME)
   check_member("licenses/${name}")
   configure_file("${text}" "${BIN}/licenses/${name}" COPYONLY)
   list(APPEND license_members "${name}")
   list(APPEND members "licenses/${name}")
endforeach()
foreach (i RANGE ${last})
   list(GET license_names ${i} name)
   list(GET license_files ${i} text)
   if (NOT EXISTS "${text}")
      message(FATAL_ERROR "the payload needs the license ${text}")
   endif()
   # Written only when its text changed.
   configure_file("${text}" "${BIN}/licenses/${name}.txt" COPYONLY)
   list(APPEND license_members "${name}.txt")
   list(APPEND members "licenses/${name}.txt")
endforeach()
# A license that the payload no longer carries leaves the folder.
file(GLOB present LIST_DIRECTORIES false RELATIVE "${BIN}/licenses" "${BIN}/licenses/*")
foreach (file ${present})
   list(FIND license_members "${file}" at)
   if (at EQUAL -1)
      file(REMOVE "${BIN}/licenses/${file}")
   endif()
endforeach()
string(REPLACE ";" ", " named "${license_names}")
message(STATUS "Payload: licenses of ${named}")

# The content of the payload: this script and each member with their SHA-256; the same content keeps the ZIP in place.
file(SHA256 "${CMAKE_CURRENT_LIST_FILE}" script)
set(content "payload.cmake ${script}\n")
foreach (member ${members})
   file(SHA256 "${BIN}/${member}" digest)
   string(APPEND content "${member} ${digest}\n")
endforeach()
if (EXISTS "${PAYLOAD}" AND EXISTS "${PAYLOAD}.content")
   file(READ "${PAYLOAD}.content" previous)
   if (previous STREQUAL content)
      message(STATUS "Payload: unchanged")
      return()
   endif()
endif()

# The list goes in a file, which a command line of any length takes.
get_filename_component(payload_dir "${PAYLOAD}" DIRECTORY)
file(MAKE_DIRECTORY "${payload_dir}")
string(REPLACE ";" "\n" listed "${members}")
file(WRITE "${PAYLOAD}.files" "${listed}\n")
file(REMOVE "${PAYLOAD}.new")
execute_process(COMMAND "${CMAKE_COMMAND}" -E tar cf "${PAYLOAD}.new" --format=zip "--mtime=2026-01-01 00:00:00"
   "--files-from=${PAYLOAD}.files" WORKING_DIRECTORY "${BIN}" RESULT_VARIABLE result)
if (NOT result EQUAL 0 OR NOT EXISTS "${PAYLOAD}.new")
   message(FATAL_ERROR "the payload could not be written (${result})")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${PAYLOAD}.new" "${PAYLOAD}" RESULT_VARIABLE result)
file(REMOVE "${PAYLOAD}.new")
if (NOT result EQUAL 0)
   file(REMOVE "${PAYLOAD}.content")
   message(FATAL_ERROR "the payload could not replace ${PAYLOAD} (${result})")
endif()
file(WRITE "${PAYLOAD}.content" "${content}")
