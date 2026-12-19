#pragma once

#include "model_meta.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace bonsai {

// Zero-dependency mmap-based GGUF v3 reader.
// All tensor data pointers and tokenizer string_views point directly into the
// read-only mmap'd file, so keep GgufFile alive while using them.
class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    GgufFile(GgufFile&& other) noexcept;
    GgufFile& operator=(GgufFile&& other) noexcept;

    bool open(const std::string& path, std::string* err = nullptr);
    void close();

    bool        is_open() const noexcept { return base_ != nullptr; }
    const void* base_ptr() const noexcept { return base_; }
    size_t      file_size() const noexcept { return file_size_; }
    size_t      data_offset() const noexcept { return data_offset_; }
    uint32_t    alignment() const noexcept { return alignment_; }
    uint32_t    version() const noexcept { return version_; }

    const ModelMeta&               meta() const noexcept { return meta_; }
    const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }

    const TensorInfo* find_tensor(std::string_view name) const noexcept;
    const TensorInfo& require_tensor(std::string_view name) const;

    // Zero-copy views into mmap'd GGUF tokenizer arrays
    const std::vector<std::string_view>& vocab_tokens() const noexcept { return vocab_tokens_; }
    const std::vector<int32_t>&          vocab_token_types() const noexcept { return vocab_token_types_; }
    const std::vector<std::string_view>& vocab_merges() const noexcept { return vocab_merges_; }

private:
    int    fd_          = -1;
    void*  base_        = nullptr;
    size_t file_size_   = 0;
    size_t data_offset_ = 0;
    uint32_t version_   = 0;
    uint32_t alignment_ = 32;

    ModelMeta                                       meta_;
    std::vector<TensorInfo>                         tensors_;
    std::unordered_map<std::string_view, size_t>    tensor_index_;

    std::vector<std::string_view> vocab_tokens_;
    std::vector<int32_t>          vocab_token_types_;
    std::vector<std::string_view> vocab_merges_;
};

} // namespace bonsai
