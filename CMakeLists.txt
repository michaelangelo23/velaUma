cmake_minimum_required(VERSION 3.20)
project(velaUma C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

find_package(Vulkan REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED liburing)

add_compile_options(-O2 -Wall -Wextra -Werror)

add_library(velaCore STATIC
    src/vk/vkCtx.c
    src/vk/gateStats.c
    src/arena/dmaArena.c
)
target_include_directories(velaCore PUBLIC include ${LIBURING_INCLUDE_DIRS})
target_link_libraries(velaCore PUBLIC Vulkan::Vulkan m Threads::Threads ${LIBURING_LIBRARIES})

add_executable(gateG1Bus gates/gateG1Bus.c)
target_link_libraries(gateG1Bus PRIVATE velaCore)

add_executable(gateG2DmaBuf gates/gateG2DmaBuf.c)
target_link_libraries(gateG2DmaBuf PRIVATE velaCore)

enable_testing()
add_executable(testCore tests/testCore.c)
target_link_libraries(testCore PRIVATE velaCore)
add_test(NAME testCore COMMAND testCore)
