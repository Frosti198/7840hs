#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

struct PowerSample {
    double avg_watts = 0.0;
    double avg_sclk_mhz = 0.0;
    int samples = 0;
};

class GpuTelemetry {
public:
    GpuTelemetry() {
        // Discover power1_average and pp_dpm_sclk under /sys/class/drm/card*
        for (int c = 0; c < 4; ++c) {
            std::string sclk = "/sys/class/drm/card" + std::to_string(c) + "/device/pp_dpm_sclk";
            std::ifstream fs(sclk);
            if (fs.good()) {
                sclk_path_ = sclk;
                for (int h = 0; h < 12; ++h) {
                    std::string p = "/sys/class/drm/card" + std::to_string(c) +
                                    "/device/hwmon/hwmon" + std::to_string(h) + "/power1_average";
                    std::ifstream fp(p);
                    if (fp.good()) {
                        power_path_ = p;
                        break;
                    }
                }
                break;
            }
        }
    }

    void start() {
        running_.store(true, std::memory_order_relaxed);
        sum_w_ = 0.0;
        sum_mhz_ = 0.0;
        count_ = 0;
        worker_ = std::thread([this]() {
            while (running_.load(std::memory_order_relaxed)) {
                double w = read_watts();
                double mhz = read_sclk_mhz();
                if (w > 0.0) {
                    sum_w_ += w;
                    sum_mhz_ += mhz;
                    ++count_;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        });
    }

    PowerSample stop() {
        running_.store(false, std::memory_order_relaxed);
        if (worker_.joinable()) worker_.join();
        PowerSample s;
        s.samples = count_;
        if (count_ > 0) {
            s.avg_watts = sum_w_ / count_;
            s.avg_sclk_mhz = sum_mhz_ / count_;
        } else {
            s.avg_watts = read_watts();
            s.avg_sclk_mhz = read_sclk_mhz();
        }
        return s;
    }

    double read_watts() const {
        if (power_path_.empty()) return 0.0;
        std::ifstream f(power_path_);
        long long uw = 0;
        if (f >> uw) return (double)uw * 1e-6;
        return 0.0;
    }

    double read_sclk_mhz() const {
        if (sclk_path_.empty()) return 0.0;
        std::ifstream f(sclk_path_);
        std::string line;
        while (std::getline(f, line)) {
            if (line.find('*') != std::string::npos) {
                auto pos = line.find(':');
                if (pos != std::string::npos) {
                    return std::stod(line.substr(pos + 1));
                }
            }
        }
        return 0.0;
    }

private:
    std::string power_path_;
    std::string sclk_path_;
    std::atomic<bool> running_{false};
    std::thread worker_;
    double sum_w_ = 0.0;
    double sum_mhz_ = 0.0;
    int count_ = 0;
};
