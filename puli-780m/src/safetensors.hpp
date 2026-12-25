#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct StTensorInfo {
    std::string dtype;         // "U8", "I8", "F16", "BF16", "F32"
    std::vector<int64_t> shape;
    size_t data_offset = 0;    // offset from start of tensor data block
    size_t nbytes = 0;
};

class SafeTensorsFile {
public:
    SafeTensorsFile() = default;
    ~SafeTensorsFile();

    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;
    SafeTensorsFile(SafeTensorsFile&& other) noexcept;
    SafeTensorsFile& operator=(SafeTensorsFile&& other) noexcept;

    bool open(const std::string& path);
    void prefetch() const;
    void close();

    bool has(const std::string& name) const;
    const StTensorInfo& info(const std::string& name) const;
    const uint8_t* data(const std::string& name) const;

    const std::unordered_map<std::string, StTensorInfo>& tensors() const { return tensors_; }

private:
    int fd_ = -1;
    uint8_t* map_ = nullptr;
    size_t file_size_ = 0;
    size_t data_start_ = 0;
    std::unordered_map<std::string, StTensorInfo> tensors_;
};
