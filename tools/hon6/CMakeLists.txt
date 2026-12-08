# hon6：千问4 专用推理引擎（HIP）
enable_language(HIP)
set(TARGET hon6)
add_executable(${TARGET} hon6.cpp)
set_source_files_properties(hon6.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/ggml/src)
target_link_libraries(${TARGET} PRIVATE llama ggml ggml-base)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
set_target_properties(${TARGET} PROPERTIES HIP_ARCHITECTURES gfx1151)

add_executable(hon6t hon6t.cpp)
set_source_files_properties(hon6t.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(hon6t PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/ggml/src ${CMAKE_SOURCE_DIR}/vendor)
target_link_libraries(hon6t PRIVATE llama ggml ggml-base cpp-httplib)
target_compile_features(hon6t PRIVATE cxx_std_17)
if(HON6T_DEFS)
    target_compile_definitions(hon6t PRIVATE ${HON6T_DEFS})   # 实验用：-DHON6T_DEFS="HON6_SB=1"
endif()
set_target_properties(hon6t PROPERTIES HIP_ARCHITECTURES gfx1151)

# hon6rt：hon6t 的生成核心做成共享库，给 llama-server 用（状态迁移 + 投机生成 + 显卡采样）
add_library(hon6rt SHARED hon6t.cpp)
set_source_files_properties(hon6t.cpp TARGET_DIRECTORY hon6rt PROPERTIES LANGUAGE HIP)
target_compile_definitions(hon6rt PRIVATE HON6RT_LIB)
target_include_directories(hon6rt PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/ggml/src ${CMAKE_SOURCE_DIR}/vendor)
target_link_libraries(hon6rt PRIVATE llama ggml ggml-base cpp-httplib)
target_compile_features(hon6rt PRIVATE cxx_std_17)
set_target_properties(hon6rt PROPERTIES HIP_ARCHITECTURES gfx1151 POSITION_INDEPENDENT_CODE ON)
