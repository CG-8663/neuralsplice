#pragma once

#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <string>

inline std::string splash_module_path() {
    const char *module = std::getenv("SPLASH_METALLIB");
    if (module && *module) return module;
    Dl_info image{};
    if (!dladdr(reinterpret_cast<const void *>(&splash_module_path), &image) || !image.dli_fname)
        throw std::runtime_error("cannot locate splash worker; set SPLASH_METALLIB");
    const auto dir = std::filesystem::canonical(image.dli_fname).parent_path();
    for (const auto *name : {"splash.metallib", "build/splash.metallib"}) {
        if (std::filesystem::is_regular_file(dir / name)) return (dir / name).string();
    }
    throw std::runtime_error("splash.metallib not found under " + dir.string() + "; set SPLASH_METALLIB");
}
