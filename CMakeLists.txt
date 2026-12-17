cmake_minimum_required(VERSION 3.20)
project(velaUma C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

find_package(Vulkan REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED liburing)
find_program(GLSLANG glslangValidator REQUIRED)
find_program(SPIRV_VAL spirv-val REQUIRED)

add_compile_options(-O2 -Wall -Wextra -Werror)

add_library(velaCore STATIC
    src/vk/vkCtx.c
    src/vk/gateStats.c
    src/arena/dmaArena.c
)
target_include_directories(velaCore PUBLIC include ${LIBURING_INCLUDE_DIRS})
target_link_libraries(velaCore PUBLIC Vulkan::Vulkan m Threads::Threads ${LIBURING_LIBRARIES})

file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/shaders)
function(add_spirv_shader targetName compFile spvOut)
    add_custom_command(
        OUTPUT ${spvOut}
        COMMAND ${GLSLANG} -V --target-env vulkan1.3 ${compFile} -o ${spvOut}
        COMMAND ${SPIRV_VAL} --target-env vulkan1.3 ${spvOut}
        DEPENDS ${compFile}
    )
    add_custom_target(${targetName} DEPENDS ${spvOut})
endfunction()

add_spirv_shader(velaG2Shader      ${CMAKE_SOURCE_DIR}/shaders/g2ReadSum.comp     ${CMAKE_BINARY_DIR}/shaders/g2ReadSum.spv)
add_spirv_shader(velaG3Shader      ${CMAKE_SOURCE_DIR}/shaders/g3ReadBw.comp      ${CMAKE_BINARY_DIR}/shaders/g3ReadBw.spv)
add_spirv_shader(velaG4Fp32Shader  ${CMAKE_SOURCE_DIR}/shaders/g4Int8Fp32.comp    ${CMAKE_BINARY_DIR}/shaders/g4Int8Fp32.spv)
add_spirv_shader(velaG4Fp16Shader  ${CMAKE_SOURCE_DIR}/shaders/g4Int8Fp16x2.comp  ${CMAKE_BINARY_DIR}/shaders/g4Int8Fp16x2.spv)
add_spirv_shader(velaG4Int4Shader  ${CMAKE_SOURCE_DIR}/shaders/g4Int4Fp16x2.comp  ${CMAKE_BINARY_DIR}/shaders/g4Int4Fp16x2.spv)

add_executable(gateG1Bus gates/gateG1Bus.c)
target_link_libraries(gateG1Bus PRIVATE velaCore)

add_executable(gateG2DmaBuf gates/gateG2DmaBuf.c)
target_link_libraries(gateG2DmaBuf PRIVATE velaCore)
add_dependencies(gateG2DmaBuf velaG2Shader)

add_executable(gateG3SnoopBw gates/gateG3SnoopBw.c)
target_link_libraries(gateG3SnoopBw PRIVATE velaCore)
add_dependencies(gateG3SnoopBw velaG3Shader)

add_executable(gateG4Shader gates/gateG4Shader.c)
target_link_libraries(gateG4Shader PRIVATE velaCore)
add_dependencies(gateG4Shader velaG4Fp32Shader velaG4Fp16Shader velaG4Int4Shader)

enable_testing()
add_executable(testCore tests/testCore.c)
target_link_libraries(testCore PRIVATE velaCore)
add_test(NAME testCore COMMAND testCore)
