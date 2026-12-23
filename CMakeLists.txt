cmake_minimum_required(VERSION 3.20)
project(velaUma C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

find_package(Vulkan REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED liburing)
pkg_check_modules(LIBBPF REQUIRED libbpf)
find_program(GLSLANG glslangValidator REQUIRED)
find_program(SPIRV_VAL spirv-val REQUIRED)
find_program(BPFTOOL bpftool REQUIRED)

add_compile_options(-O2 -Wall -Wextra -Werror)

add_library(velaCore STATIC
    src/vk/vkCtx.c
    src/vk/gateStats.c
    src/vk/velaVk.c
    src/arena/dmaArena.c
    src/arena/velaRing.c
    src/crypto/velaShaNi.c
    src/storage/velaFormat.c
    src/storage/velaDocs.c
    src/storage/velaBundle.c
    src/storage/velaBundleOps.c
    src/storage/velaVisQuery.c
    src/embed/velaEmbed.c
    src/index/velaTopK.c
    src/index/velaPipe.c
    src/index/velaIndex.c
    src/index/velaLex.c
    src/index/velaGraph.c
    src/bpf/velaScx.c
)
target_include_directories(velaCore PUBLIC include ${LIBURING_INCLUDE_DIRS} ${LIBBPF_INCLUDE_DIRS})
target_link_libraries(velaCore PUBLIC Vulkan::Vulkan m z Threads::Threads ${LIBURING_LIBRARIES} ${LIBBPF_LIBRARIES})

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
add_spirv_shader(velaInt4Shader    ${CMAKE_SOURCE_DIR}/shaders/velaInt4.comp      ${CMAKE_BINARY_DIR}/shaders/velaInt4.spv)
add_spirv_shader(velaInt8Shader    ${CMAKE_SOURCE_DIR}/shaders/velaInt8.comp      ${CMAKE_BINARY_DIR}/shaders/velaInt8.spv)

file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/bpf)
add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/bpf/vmlinux.h
    COMMAND ${BPFTOOL} btf dump file /sys/kernel/btf/vmlinux format c > ${CMAKE_BINARY_DIR}/bpf/vmlinux.h
)
add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/bpf/scxVela.bpf.o
    COMMAND clang -O2 -g -target bpf -D__TARGET_ARCH_x86 -I${CMAKE_SOURCE_DIR}/include -I${CMAKE_BINARY_DIR}/bpf -c ${CMAKE_SOURCE_DIR}/bpf/scxVela.bpf.c -o ${CMAKE_BINARY_DIR}/bpf/scxVela.bpf.o
    DEPENDS ${CMAKE_SOURCE_DIR}/bpf/scxVela.bpf.c ${CMAKE_SOURCE_DIR}/include/velaBpfShared.h ${CMAKE_BINARY_DIR}/bpf/vmlinux.h
)
add_custom_target(velaBpfObj DEPENDS ${CMAKE_BINARY_DIR}/bpf/scxVela.bpf.o)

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

add_executable(gateG5Scx gates/gateG5Scx.c)
target_compile_definitions(gateG5Scx PRIVATE VELA_BPF_OBJ_PATH="${CMAKE_BINARY_DIR}/bpf/scxVela.bpf.o")
target_include_directories(gateG5Scx PRIVATE ${LIBBPF_INCLUDE_DIRS})
target_link_libraries(gateG5Scx PRIVATE velaCore ${LIBBPF_LIBRARIES})
add_dependencies(gateG5Scx velaBpfObj)

add_executable(velaPack tools/velaPack.c)
target_link_libraries(velaPack PRIVATE velaCore)

add_executable(velaReplay tools/velaReplay.c)
target_link_libraries(velaReplay PRIVATE velaCore)

add_executable(velaQuery tools/velaQuery.c)
target_compile_definitions(velaQuery PRIVATE VELA_SHADER_DIR="${CMAKE_BINARY_DIR}/shaders")
target_link_libraries(velaQuery PRIVATE velaCore)
add_dependencies(velaQuery velaInt4Shader velaInt8Shader)

add_executable(benchPhase1Scan gates/benchPhase1Scan.c)
target_link_libraries(benchPhase1Scan PRIVATE velaCore)

add_executable(benchPhase2Rerank gates/benchPhase2Rerank.c)
target_compile_definitions(benchPhase2Rerank PRIVATE VELA_SHADER_DIR="${CMAKE_BINARY_DIR}/shaders")
target_link_libraries(benchPhase2Rerank PRIVATE velaCore)
add_dependencies(benchPhase2Rerank velaInt4Shader velaInt8Shader)

add_executable(benchPhase4Ablate gates/benchPhase4Ablate.c)
target_compile_definitions(benchPhase4Ablate PRIVATE VELA_SHADER_DIR="${CMAKE_BINARY_DIR}/shaders" VELA_BPF_OBJ_PATH="${CMAKE_BINARY_DIR}/bpf/scxVela.bpf.o")
target_link_libraries(benchPhase4Ablate PRIVATE velaCore)
add_dependencies(benchPhase4Ablate velaInt4Shader velaInt8Shader velaBpfObj)

add_executable(benchV2Real gates/benchV2Real.c)
target_compile_definitions(benchV2Real PRIVATE VELA_SHADER_DIR="${CMAKE_BINARY_DIR}/shaders")
target_link_libraries(benchV2Real PRIVATE velaCore)
add_dependencies(benchV2Real velaInt4Shader velaInt8Shader)

enable_testing()
add_executable(testCore tests/testCore.c)
target_compile_definitions(testCore PRIVATE VELA_SHADER_DIR="${CMAKE_BINARY_DIR}/shaders")
target_link_libraries(testCore PRIVATE velaCore)
add_dependencies(testCore velaInt4Shader velaInt8Shader)
add_test(NAME testCore COMMAND testCore)

add_executable(testV22 tests/testV22.c)
target_link_libraries(testV22 PRIVATE velaCore)
add_test(NAME testV22 COMMAND testV22)

add_executable(testLex tests/testLex.c)
target_link_libraries(testLex PRIVATE velaCore)
add_test(NAME testLex COMMAND testLex)
