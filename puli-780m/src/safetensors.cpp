#include "safetensors.hpp"
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

SafeTensorsFile::~SafeTensorsFile() {
    close();
}

SafeTensorsFile::SafeTensorsFile(SafeTensorsFile&& o) noexcept
    : fd_(o.fd_), map_(o.map_), file_size_(o.file_size_),
      data_start_(o.data_start_), tensors_(std::move(o.tensors_)) {
    o.fd_ = -1;
    o.map_ = nullptr;
    o.file_size_ = 0;
    o.data_start_ = 0;
}

SafeTensorsFile& SafeTensorsFile::operator=(SafeTensorsFile&& o) noexcept {
    if (this != &o) {
        close();
        fd_ = o.fd_;
        map_ = o.map_;
        file_size_ = o.file_size_;
        data_start_ = o.data_start_;
        tensors_ = std::move(o.tensors_);
        o.fd_ = -1;
        o.map_ = nullptr;
        o.file_size_ = 0;
        o.data_start_ = 0;
    }
    return *this;
}

void SafeTensorsFile::prefetch() const {
    if (map_ && file_size_) {
        (void)madvise(map_, file_size_, MADV_WILLNEED);
    }
}

void SafeTensorsFile::close() {
    if (map_ && file_size_) {
        munmap(map_, file_size_);
    }
    if (fd_ >= 0) {
        // Pass 22: Evict loaded weight file from Linux page cache (-6.4 GiB peak RAM pressure!)
        (void)posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd_);
    }
    fd_ = -1;
    map_ = nullptr;
    file_size_ = 0;
    data_start_ = 0;
    tensors_.clear();
}

namespace {
// Minimal zero-dependency JSON parser for safetensors header
struct JParser {
    const char* s;
    size_t len;
    size_t p = 0;

    void skip_ws() {
        while (p < len && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++;
    }

    bool expect(char c) {
        skip_ws();
        if (p < len && s[p] == c) { p++; return true; }
        return false;
    }

    std::string parse_string() {
        skip_ws();
        if (p >= len || s[p] != '"') throw std::runtime_error("st json: expected '\"'");
        p++;
        std::string out;
        while (p < len && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < len) {
                p++;
                char e = s[p++];
                if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else if (e == 'r') out.push_back('\r');
                else out.push_back(e);
            } else {
                out.push_back(s[p++]);
            }
        }
        if (p >= len || s[p] != '"') throw std::runtime_error("st json: unterminated string");
        p++;
        return out;
    }

    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (p < len && s[p] == '-') { neg = true; p++; }
        int64_t v = 0;
        while (p < len && s[p] >= '0' && s[p] <= '9') {
            v = v * 10 + (s[p++] - '0');
        }
        return neg ? -v : v;
    }

    void skip_value() {
        skip_ws();
        if (p >= len) return;
        char c = s[p];
        if (c == '"') {
            parse_string();
        } else if (c == '{') {
            p++;
            skip_ws();
            if (p < len && s[p] == '}') { p++; return; }
            while (p < len) {
                parse_string();
                expect(':');
                skip_value();
                skip_ws();
                if (p < len && s[p] == ',') { p++; continue; }
                expect('}');
                break;
            }
        } else if (c == '[') {
            p++;
            skip_ws();
            if (p < len && s[p] == ']') { p++; return; }
            while (p < len) {
                skip_value();
                skip_ws();
                if (p < len && s[p] == ',') { p++; continue; }
                expect(']');
                break;
            }
        } else {
            while (p < len && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
                   s[p] != ' ' && s[p] != '\n' && s[p] != '\r' && s[p] != '\t') {
                p++;
            }
        }
    }
};
} // namespace

bool SafeTensorsFile::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        std::fprintf(stderr, "safetensors: failed to open %s\n", path.c_str());
        return false;
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 16) {
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    void* m = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) {
        close();
        return false;
    }
    map_ = static_cast<uint8_t*>(m);
    madvise(map_, file_size_, MADV_SEQUENTIAL);

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, map_, 8);
    if (8 + hdr_len > file_size_) {
        close();
        return false;
    }
    data_start_ = 8 + static_cast<size_t>(hdr_len);

    JParser jp{reinterpret_cast<const char*>(map_ + 8), static_cast<size_t>(hdr_len), 0};
    if (!jp.expect('{')) { close(); return false; }
    jp.skip_ws();
    while (jp.p < jp.len && jp.s[jp.p] != '}') {
        std::string key = jp.parse_string();
        jp.expect(':');
        if (key == "__metadata__") {
            jp.skip_value();
        } else {
            StTensorInfo ti;
            jp.expect('{');
            jp.skip_ws();
            while (jp.p < jp.len && jp.s[jp.p] != '}') {
                std::string f = jp.parse_string();
                jp.expect(':');
                if (f == "dtype") {
                    ti.dtype = jp.parse_string();
                } else if (f == "shape") {
                    jp.expect('[');
                    jp.skip_ws();
                    while (jp.p < jp.len && jp.s[jp.p] != ']') {
                        ti.shape.push_back(jp.parse_int());
                        jp.skip_ws();
                        if (jp.p < jp.len && jp.s[jp.p] == ',') jp.p++;
                    }
                    jp.expect(']');
                } else if (f == "data_offsets") {
                    jp.expect('[');
                    size_t a = static_cast<size_t>(jp.parse_int());
                    jp.expect(',');
                    size_t b = static_cast<size_t>(jp.parse_int());
                    jp.expect(']');
                    ti.data_offset = a;
                    ti.nbytes = b - a;
                } else {
                    jp.skip_value();
                }
                jp.skip_ws();
                if (jp.p < jp.len && jp.s[jp.p] == ',') jp.p++;
            }
            jp.expect('}');
            tensors_.emplace(std::move(key), std::move(ti));
        }
        jp.skip_ws();
        if (jp.p < jp.len && jp.s[jp.p] == ',') jp.p++;
    }
    return true;
}

bool SafeTensorsFile::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const StTensorInfo& SafeTensorsFile::info(const std::string& name) const {
    return tensors_.at(name);
}

const uint8_t* SafeTensorsFile::data(const std::string& name) const {
    const auto& ti = tensors_.at(name);
    return map_ + data_start_ + ti.data_offset;
}
