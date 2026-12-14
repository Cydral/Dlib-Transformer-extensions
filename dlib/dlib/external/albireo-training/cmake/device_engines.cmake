# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
#
# Brings the engines of the trees of the device engines (D17, cmake/device_engine.cmake) beside the programs of this
# tree, in bin/engines/<variant>, as an installation holds them: the tests and the installer take them from there.
#
#    cmake -DTREES=<tree|tree|...> -DBIN=<folder of the programs> -DSTAMP=<build of this tree>
#          -P cmake/device_engines.cmake
#
# A tree whose engine is of another build of the programs stops the build: built from an earlier configuration of
# this tree, the worker would refuse it. The files of a folder that its tree no longer holds leave it; the others are
# copied with their times, which file(COPY) uses to leave the copies already up to date in place.

foreach (v TREES BIN STAMP)
   if (NOT DEFINED ${v} OR "${${v}}" STREQUAL "")
      message(FATAL_ERROR "device_engines.cmake needs -D${v}=...")
   endif()
endforeach()
string(REPLACE "|" ";" trees "${TREES}")
foreach (tree ${trees})
   set(found FALSE)
   foreach (variant cuda openvino)
      set(from "${tree}/bin/engines/${variant}")
      if (NOT IS_DIRECTORY "${from}")
         continue()
      endif()
      set(found TRUE)
      set(stamp "")
      if (EXISTS "${from}/build-stamp.txt")
         file(READ "${from}/build-stamp.txt" stamp)
         string(STRIP "${stamp}" stamp)
      endif()
      if (NOT stamp STREQUAL STAMP)
         message(FATAL_ERROR "The engine ${variant} of ${tree} is of the build ${stamp}, these programs of ${STAMP}: "
            "build that tree again (cmake --build ${tree} --config Release), which takes the configuration of this "
            "one.")
      endif()
      set(to "${BIN}/engines/${variant}")
      file(GLOB_RECURSE held LIST_DIRECTORIES false RELATIVE "${to}" "${to}/*")
      foreach (f ${held})
         if (NOT EXISTS "${from}/${f}")
            file(REMOVE "${to}/${f}")
         endif()
      endforeach()
      file(MAKE_DIRECTORY "${to}")
      file(GLOB entries LIST_DIRECTORIES true "${from}/*")
      if (entries)
         file(COPY ${entries} DESTINATION "${to}")
      endif()
      message(STATUS "Engine ${variant} of ${tree}: beside the programs in ${to}")
   endforeach()
   if (NOT found)
      message(FATAL_ERROR "${tree} holds no engine of a device in bin/engines: configure and build it first.")
   endif()
endforeach()
