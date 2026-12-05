# Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
# License: Boost Software License   See LICENSE.txt for the full license.
#
# The payload of the installer: a ZIP of the four programs of the component and, when the window of WinUI 3 was built
# beside them (BIN/window/AlbireoTraining.exe, README.md), of the folder of that window with the runtime of the
# Windows App SDK it carries, under window/. Every file the programs load at their start travels with them, so that
# the installed folder runs on a computer that holds nothing else of the component. The licenses of the component and
# of the libraries its programs hold go with them under licenses/, as their terms ask: Mbed TLS (Apache 2.0) and
# cpp-httplib (MIT) ask for their text beside the programs, dlib (Boost) and SQLite (public domain) are named as well,
# and the Windows App SDK and WebView2 join them when the window travels, their texts read from the NuGet packages of
# the window (windows/window/packages).
#
#    cmake -DBIN=<folder of the programs> -DPAYLOAD=<ZIP to write> -DSOURCE=<folder of the component>
#          -DDLIB=<folder of dlib> -P windows/payload.cmake
#
# The members follow the rule of common/payload.h, which the installer applies again: parts of letters, digits, ".",
# "_" and "-", separated by "/", neither starting nor ending with a dot, no device name of Windows, 200 characters at
# most. What a debugger or the linker writes beside a program stays out, and so does what the window writes when it
# runs from that folder (a folder of data of WebView2). The ZIP is made again only when the names or the SHA-256 of its
# members changed (PAYLOAD.content), the times of the files aside, so that the installer is linked again only when
# the content of its payload changed.

cmake_minimum_required(VERSION 3.16)

foreach (v BIN PAYLOAD SOURCE DLIB)
   if (NOT DEFINED ${v} OR "${${v}}" STREQUAL "")
      message(FATAL_ERROR "payload.cmake needs -D${v}=...")
   endif()
endforeach()

set(members albireo-training-service.exe albireo-training-collector.exe albireo-training-worker.exe
   albireo-training.exe)
foreach (program ${members})
   if (NOT EXISTS "${BIN}/${program}")
      message(FATAL_ERROR "the payload needs ${BIN}/${program}")
   endif()
endforeach()

if (EXISTS "${BIN}/window/AlbireoTraining.exe")
   file(GLOB_RECURSE window_files LIST_DIRECTORIES false RELATIVE "${BIN}/window" "${BIN}/window/*")
   list(SORT window_files)
   set(skipped 0)
   foreach (file ${window_files})
      string(TOLOWER "${file}" lower)
      if (lower MATCHES "\\.(pdb|lib|exp|ilk|iobj|ipdb|log|tlog|lastbuildstate)$" OR lower MATCHES "\\.webview2(/|$)")
         math(EXPR skipped "${skipped} + 1")
         continue()
      endif()
      set(member "window/${file}")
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
      list(APPEND members "${member}")
   endforeach()
   list(LENGTH window_files found)
   math(EXPR carried "${found} - ${skipped}")
   message(STATUS "Payload: the window of WinUI 3 and its runtime, ${carried} files")
else()
   message(STATUS "Payload: no window of WinUI 3 in ${BIN}/window, the icon opens its own window")
endif()

# The licenses, copied in BIN/licenses, which the ZIP takes from there as the programs.
set(license_names albireo-training dlib mbedtls cpp-httplib sqlite)
set(license_files "${SOURCE}/resources/license.txt" "${DLIB}/LICENSE.txt" "${DLIB}/external/mbedtls/LICENSE"
   "${DLIB}/external/httplib/LICENSE" "${DLIB}/external/sqlite/README.txt")
if (EXISTS "${BIN}/window/AlbireoTraining.exe")
   # The text of each NuGet package whose libraries travel with the window, of its latest version restored: the
   # Windows App SDK always, WebView2 when one of its libraries is in the folder of the window.
   file(GLOB webview2 LIST_DIRECTORIES false "${BIN}/window/*WebView2*.dll")
   set(window_packages Microsoft.WindowsAppSDK)
   if (webview2)
      list(APPEND window_packages Microsoft.Web.WebView2)
   endif()
   foreach (package ${window_packages})
      set(packages "${SOURCE}/windows/window/packages")
      file(GLOB found LIST_DIRECTORIES false "${packages}/${package}.*/license.txt"
         "${packages}/${package}.*/LICENSE.txt" "${packages}/${package}.*/LICENSE")
      set(text "")
      set(text_version "0")
      foreach (candidate ${found})
         get_filename_component(folder "${candidate}" DIRECTORY)
         get_filename_component(folder "${folder}" NAME)
         string(LENGTH "${package}." prefix)
         string(SUBSTRING "${folder}" ${prefix} -1 version)
         if (version MATCHES "^[0-9]+(\\.[0-9]+)*$" AND version VERSION_GREATER text_version)
            set(text "${candidate}")
            set(text_version "${version}")
         endif()
      endforeach()
      if (text)
         string(TOLOWER "${package}" lower)
         string(REPLACE "microsoft.web.webview2" "webview2" lower "${lower}")
         string(REPLACE "microsoft.windowsappsdk" "windows-app-sdk" lower "${lower}")
         list(APPEND license_names "${lower}")
         list(APPEND license_files "${text}")
      else()
         message(STATUS "Payload: no license of ${package} in ${SOURCE}/windows/window/packages: restore the packages "
            "of the window before its build")
      endif()
   endforeach()
endif()
file(MAKE_DIRECTORY "${BIN}/licenses")
list(LENGTH license_names license_count)
math(EXPR last "${license_count} - 1")
set(license_members)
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

# The list goes in a file: the runtime of the window holds hundreds of names, more than a command line takes.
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
