cmake_minimum_required (VERSION 3.20.1)

project(test-hybrid_open)

if(NOT ${PHARE_PROJECT_DIR} STREQUAL ${CMAKE_BINARY_DIR})
  file(GLOB PYFILES "*.py")
  file(COPY ${PYFILES} DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
endif()

if(HighFive AND testMPI)

  ## These test use dump diagnostics so require HighFive!
  set(dir ${CMAKE_CURRENT_BINARY_DIR})

  # a restart keeps the memory of the open faces, without and with a level 1 that touches them
  phare_mpi_python3_exec(11 4 hybrid_open_restart_2d open_restart_2d.py ${dir})
  phare_mpi_python3_exec(11 4 hybrid_open_restart_2d_refine open_restart_2d.py ${dir} --refine)
endif()
