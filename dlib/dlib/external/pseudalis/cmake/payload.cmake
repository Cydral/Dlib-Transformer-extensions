# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
#
# Packs the programs of a build into the payload of the installer (cmake -P): the service,
# its engines, the icon, the commands of the Explorer, the web application and the licenses,
# as a ZIP archive whose paths are those of the installation.

file(REMOVE_RECURSE ${STAGE})
file(MAKE_DIRECTORY ${STAGE}/licenses)
file(COPY ${BIN_DIR}/pseudalis-service.exe ${BIN_DIR}/pseudalis-tray.exe ${BIN_DIR}/pseudalis.exe
   ${BIN_DIR}/pseudalis-engine.dll ${BIN_DIR}/pseudalis-engine-avx2.dll DESTINATION ${STAGE})
file(COPY ${BIN_DIR}/web DESTINATION ${STAGE})
configure_file(${SOURCE_DIR}/resources/license.txt ${STAGE}/licenses/pseudalis.txt COPYONLY)
configure_file(${DLIB_DIR}/../LICENSE.txt ${STAGE}/licenses/dlib.txt COPYONLY)
configure_file(${DLIB_DIR}/external/mbedtls/LICENSE ${STAGE}/licenses/mbedtls.txt COPYONLY)
configure_file(${DLIB_DIR}/external/httplib/LICENSE ${STAGE}/licenses/cpp-httplib.txt COPYONLY)
configure_file(${DLIB_DIR}/external/zlib/README ${STAGE}/licenses/zlib.txt COPYONLY)
configure_file(${DLIB_DIR}/external/sqlite/README.txt ${STAGE}/licenses/sqlite.txt COPYONLY)
configure_file(${SWAGGER_DIR}/LICENSE ${STAGE}/licenses/swagger-ui.txt COPYONLY)

file(GLOB entries RELATIVE ${STAGE} ${STAGE}/*)
file(REMOVE ${OUTPUT})
execute_process(COMMAND ${CMAKE_COMMAND} -E chdir ${STAGE}
   ${CMAKE_COMMAND} -E tar cf ${OUTPUT} --format=zip ${entries}
   RESULT_VARIABLE rc)
if (NOT rc EQUAL 0)
   message(FATAL_ERROR "the payload could not be packed")
endif()
