// SPDX-License-Identifier: MIT

#include "runtime-probe.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

const std::vector<std::string> & ggml_metalium_runtime_root_kernels() {
    static const std::vector<std::string> kernels = {
        "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/reader_interleaved.cpp",
        "ttnn/cpp/ttnn/operations/transformer/sdpa_decode/device/kernels/dataflow/reader_decode_all.cpp",
        "ttnn/cpp/ttnn/operations/data_movement/scatter/device/kernels/dataflow/reader_scatter.cpp",
    };
    return kernels;
}

ggml_metalium_runtime_root ggml_metalium_probe_runtime_root(
        const char * env_root, const std::string & module_path, const std::string & install_root) {
    auto holds_tt_metal = [](const fs::path & root) {
        std::error_code ec;
        return !root.empty() && fs::is_directory(root / "tt_metal", ec);
    };
    if (env_root != nullptr) {
        if (holds_tt_metal(env_root)) {
            return {env_root, "TT_METAL_RUNTIME_ROOT", ""};
        }
        return {"", "", "TT_METAL_RUNTIME_ROOT=\"" + std::string(env_root) + "\" has no tt_metal/ directory"};
    }
    // what a searched root lacks: "" when it is complete
    auto lacks = [&](const fs::path & root) -> std::string {
        if (!holds_tt_metal(root)) {
            return "tt_metal/";
        }
        for (const std::string & kernel : ggml_metalium_runtime_root_kernels()) {
            std::error_code ec;
            if (!fs::is_regular_file(root / kernel, ec)) {
                return kernel;
            }
        }
        return "";
    };
    std::vector<std::pair<fs::path, const char *>> candidates;
    if (!module_path.empty()) {
        const fs::path dir = fs::path(module_path).parent_path();
        candidates.emplace_back(dir / "tt-metalium", "next to the backend library");
        candidates.emplace_back((dir / ".." / "libexec" / "tt-metalium").lexically_normal(), "in the backend library's prefix");
    }
    if (!install_root.empty()) {
        candidates.emplace_back(install_root, "the tt-metal install the build linked");
    }
    std::string searched;
    bool kernels_missing = false;
    for (const auto & [root, source] : candidates) {
        const std::string missing = lacks(root);
        if (missing.empty()) {
            return {root.string(), source, ""};
        }
        kernels_missing = kernels_missing || missing != "tt_metal/";
        searched += (searched.empty() ? " " : "; ") + root.string() + " (no " + missing + ")";
    }
    return {"", "", "TT_METAL_RUNTIME_ROOT is unset and no search path is a complete tt-metal runtime root:" +
        (searched.empty() ? std::string(" (none)") : searched) +
        (kernels_missing ? "; tt-metal installs older than v0.80.0-dev20260923 lack these kernel sources" : "")};
}

std::string ggml_metalium_probe_devices(const std::string & dev_dir, const std::string & sys_dir, const char * visible) {
    auto digits = [](const std::string & s) {
        return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
    };
    std::error_code ec;
    if (!fs::is_directory(dev_dir, ec)) {
        return "no Tenstorrent device: " + dev_dir + " does not exist";
    }
    struct device {
        std::string name;
        std::string bdf;  // empty when sysfs has none
        unsigned long pci_id;
    };
    std::vector<device> devices;
    for (const fs::directory_entry & entry : fs::directory_iterator(dev_dir, ec)) {
        const std::string name = entry.path().filename().string();
        if (!digits(name)) {
            continue;
        }
        const fs::path pci = fs::path(sys_dir) / ("tenstorrent!" + name) / "device";
        std::error_code pci_ec;
        const fs::path pci_dir = fs::canonical(pci, pci_ec);
        unsigned long pci_id = 0;
        std::ifstream pci_id_file(pci / "device");
        pci_id_file >> std::hex >> pci_id;
        devices.push_back({name, pci_ec ? std::string() : pci_dir.filename().string(), pci_id});
    }
    // UMD's order: by PCI address. A device without one is last and has no index.
    std::sort(devices.begin(), devices.end(), [](const device & a, const device & b) {
        return std::make_pair(a.bdf.empty(), a.bdf) < std::make_pair(b.bdf.empty(), b.bdf);
    });
    const size_t addressed = std::count_if(devices.begin(), devices.end(), [](const device & d) { return !d.bdf.empty(); });

    std::set<size_t> chosen;
    if (visible == nullptr) {
        for (size_t i = 0; i < devices.size(); ++i) {
            chosen.insert(i);
        }
    } else {
        const std::string refusal = "TT_VISIBLE_DEVICES=\"" + std::string(visible) + "\": ";
        std::stringstream tokens(visible);
        std::string token;
        while (std::getline(tokens, token, ',')) {
            token.erase(token.find_last_not_of(" \n\r\t") + 1);
            token.erase(0, token.find_first_not_of(" \n\r\t"));
            if (token.empty()) {
                continue;
            }
            const bool bdf = token.find_first_of(":.") != std::string::npos &&
                token.find_first_not_of("0123456789abcdefABCDEF.:") == std::string::npos;
            if (bdf) {
                const size_t before = chosen.size();
                for (size_t i = 0; i < addressed; ++i) {
                    if (devices[i].bdf.find(token) != std::string::npos) {
                        chosen.insert(i);
                    }
                }
                if (chosen.size() == before) {
                    return refusal + token + " matches no device's PCI address";
                }
            } else if (digits(token)) {
                if (token.size() > 9 || std::stoul(token) >= addressed) {
                    return refusal + "index " + token + " is not below the device count " + std::to_string(addressed);
                }
                chosen.insert(std::stoul(token));
            } else {
                return refusal + token + " is neither a PCI address nor an index";
            }
        }
        if (chosen.empty()) {
            return refusal + "selects no device";
        }
    }
    if (chosen.empty()) {
        return "no Tenstorrent device in " + dev_dir;
    }
    for (size_t i : chosen) {
        const device & d = devices[i];
        if (d.pci_id != 0 && d.pci_id != 0x401e && d.pci_id != 0xb140) {
            char id[16];
            snprintf(id, sizeof(id), "0x%04lx", d.pci_id);
            return dev_dir + "/" + d.name + " (" + (d.bdf.empty() ? "no PCI address" : d.bdf) + ") is PCI device " + id +
                ", not a Wormhole B0 (0x401e) or a Blackhole (0xb140)";
        }
    }
    return "";
}
