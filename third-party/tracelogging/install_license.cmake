# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Included right after project(tracelogging) in microsoft/tracelogging's LTTng/
# project, through CMAKE_PROJECT_tracelogging_INCLUDE: installs the repository's
# license with TheRock's build (the doc component).
include(GNUInstallDirs)
install(FILES "${PROJECT_SOURCE_DIR}/../LICENSE"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/tracelogging")
