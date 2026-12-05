# Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
# License: Boost Software License   See LICENSE.txt for the full license.
#
# The SDK of WebView2 (the NuGet package Microsoft.Web.WebView2, under the BSD license of its LICENSE.txt), which the
# window of the component builds with: its header, and the loader it loads beside the programs. The package of the
# version below is downloaded once into the build tree, checked against its SHA-256 before anything of it is read,
# and extracted into a folder that takes its name once whole; ALBIREO_TRAINING_WEBVIEW2_DIR names a folder where it
# was extracted already, for a build without network. The three files the build takes (the header, the loader of x64
# and the license) are copied from either folder into webview2-verified of the build tree, checked there against their
# SHA-256, and taken from there alone, so that no other file of the folder given reaches the build; the payload checks
# the loader again. It gives TRAINING_WEBVIEW2_DIR (the verified copies, LICENSE.txt among them),
# TRAINING_WEBVIEW2_INCLUDE (the folders of the headers), TRAINING_WEBVIEW2_LOADER (WebView2Loader.dll of x64) and
# TRAINING_WEBVIEW2_LOADER_SHA256. The loaders of this version and later ones leave the variables WEBVIEW2_* aside in
# an elevated process.

# The programs of the component are of x64, as the compiler targets them: the loader the payload carries is that one.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("#if !(defined(_M_X64) || defined(__x86_64__)) || defined(_M_ARM64EC)
#error not x64
#endif
int main() { return 0; }" TRAINING_TARGETS_X64)
if (NOT TRAINING_TARGETS_X64)
   message(FATAL_ERROR "The window of the component builds for x64 alone, the loader of WebView2 it carries")
endif()

set(TRAINING_WEBVIEW2_VERSION 1.0.4078.44)
# The version of the runtime that this SDK matches (CORE_WEBVIEW_TARGET_PRODUCT_VERSION of its
# WebView2EnvironmentOptions.h), which the options of the window of an administrator give the loader.
set(TRAINING_WEBVIEW2_TARGET 150.0.4078.44)
set(TRAINING_WEBVIEW2_SHA256 dc4d1d9168df26b830398303e50210b6e1729f6ce5a7ac69d2c766852f489962)
set(TRAINING_WEBVIEW2_FILES
   "build/native/include/WebView2.h:dff1e3181ec7ec203a34ef6efa966590e0ef0ba1a5c3fe3b69da6508c2f8a02e"
   "runtimes/win-x64/native/WebView2Loader.dll:239a9d6614a6cfade62b47cdb0be36e3069eedc438c3e0647a9e7b7c84ef6ea0"
   "LICENSE.txt:0af8f1b807512aae39c2ac1aa4d0cae65cabecb6fd554b8439a5162a0d6eca55")
set(ALBIREO_TRAINING_WEBVIEW2_DIR "" CACHE PATH
   "Folder of the extracted package Microsoft.Web.WebView2, downloaded into the build tree when empty")

if (ALBIREO_TRAINING_WEBVIEW2_DIR)
   set(webview2_package "${ALBIREO_TRAINING_WEBVIEW2_DIR}")
else()
   set(webview2_package "${CMAKE_BINARY_DIR}/webview2-${TRAINING_WEBVIEW2_VERSION}")
   if (NOT IS_DIRECTORY "${webview2_package}")
      set(package "${CMAKE_BINARY_DIR}/webview2-${TRAINING_WEBVIEW2_VERSION}.nupkg")
      if (NOT EXISTS "${package}")
         message(STATUS "WebView2: download of the package ${TRAINING_WEBVIEW2_VERSION} from nuget.org")
         set(source "https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/${TRAINING_WEBVIEW2_VERSION}")
         file(DOWNLOAD "${source}/microsoft.web.webview2.${TRAINING_WEBVIEW2_VERSION}.nupkg" "${package}.part"
            TLS_VERIFY ON INACTIVITY_TIMEOUT 60 STATUS downloaded)
         list(GET downloaded 0 code)
         if (NOT code EQUAL 0)
            file(REMOVE "${package}.part")
            list(GET downloaded 1 why)
            message(FATAL_ERROR "WebView2: the package could not be downloaded (${why}); give its extracted "
               "folder with -DALBIREO_TRAINING_WEBVIEW2_DIR=<folder>")
         endif()
         file(RENAME "${package}.part" "${package}")
      endif()
      file(SHA256 "${package}" digest)
      if (NOT digest STREQUAL TRAINING_WEBVIEW2_SHA256)
         file(REMOVE "${package}")
         message(FATAL_ERROR "WebView2: the package does not match its SHA-256 (${digest}): it is removed")
      endif()
      # Extracted beside, then named once whole: an extraction cut short leaves no folder that looks complete.
      file(REMOVE_RECURSE "${webview2_package}.part")
      file(ARCHIVE_EXTRACT INPUT "${package}" DESTINATION "${webview2_package}.part"
         PATTERNS build/native/include/WebView2.h runtimes/win-x64/native/WebView2Loader.dll LICENSE.txt)
      file(RENAME "${webview2_package}.part" "${webview2_package}")
   endif()
endif()

# The three files, copied (again only when they changed) into a folder of their own, then checked there.
set(TRAINING_WEBVIEW2_DIR "${CMAKE_BINARY_DIR}/webview2-verified")
foreach (entry ${TRAINING_WEBVIEW2_FILES})
   string(REPLACE ":" ";" parts "${entry}")
   list(GET parts 0 name)
   list(GET parts 1 expected)
   if (NOT EXISTS "${webview2_package}/${name}")
      message(FATAL_ERROR "WebView2: ${webview2_package} holds no ${name}")
   endif()
   get_filename_component(leaf "${name}" NAME)
   set(copy "${TRAINING_WEBVIEW2_DIR}/${leaf}")
   if (leaf STREQUAL "WebView2.h")
      set(copy "${TRAINING_WEBVIEW2_DIR}/include/${leaf}")
   endif()
   configure_file("${webview2_package}/${name}" "${copy}" COPYONLY)
   file(SHA256 "${copy}" digest)
   if (NOT digest STREQUAL expected)
      file(REMOVE "${copy}")
      message(FATAL_ERROR "WebView2: ${webview2_package}/${name} does not match its SHA-256 (${digest}), the one "
         "of the package ${TRAINING_WEBVIEW2_VERSION}")
   endif()
   if (leaf STREQUAL "WebView2Loader.dll")
      set(TRAINING_WEBVIEW2_LOADER_SHA256 "${expected}")
   endif()
endforeach()
set(TRAINING_WEBVIEW2_LOADER "${TRAINING_WEBVIEW2_DIR}/WebView2Loader.dll")
# The header names EventToken.h, which MinGW-w64 writes eventtoken.h: a file system that tells case apart needs this
# header, which takes the one of the toolchain further down the search (#include_next), whatever the file system. It
# is written once, so that a configuration builds nothing again.
set(TRAINING_WEBVIEW2_INCLUDE "${TRAINING_WEBVIEW2_DIR}/include")
if (MINGW)
   file(WRITE "${CMAKE_BINARY_DIR}/webview2-compat/EventToken.h.new" "#include_next <eventtoken.h>\n")
   configure_file("${CMAKE_BINARY_DIR}/webview2-compat/EventToken.h.new"
      "${CMAKE_BINARY_DIR}/webview2-compat/EventToken.h" COPYONLY)
   list(APPEND TRAINING_WEBVIEW2_INCLUDE "${CMAKE_BINARY_DIR}/webview2-compat")
endif()
message(STATUS "WebView2: SDK ${TRAINING_WEBVIEW2_VERSION} in ${webview2_package}")
