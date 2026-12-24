#include "yue2/mert2_frontend.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>

namespace yue2::mert2 {
namespace {

constexpr float ceiling = 0.98F;

// The gain each sample needs, held over 10 ms either side and then averaged
// over the same span, so a transient is pulled down smoothly.
void limit_peaks(std::vector<float> & samples) {
    constexpr std::size_t radius = 240;
    const auto size = samples.size();
    std::vector<float> needed(size);
    for (std::size_t index = 0; index < size; ++index) {
        needed[index] = std::min(1.0F, ceiling / std::max(1.0e-9F, std::abs(samples[index])));
    }
    std::vector<double> sums(size + 1, 0.0);
    std::deque<std::size_t> minima;
    std::size_t next = 0;
    for (std::size_t index = 0; index < size; ++index) {
        const auto last = std::min(size, index + radius + 1);
        for (; next < last; ++next) {
            while (!minima.empty() && needed[minima.back()] >= needed[next]) minima.pop_back();
            minima.push_back(next);
        }
        while (minima.front() + radius < index) minima.pop_front();
        sums[index + 1] = sums[index] + needed[minima.front()];
    }
    for (std::size_t index = 0; index < size; ++index) {
        const auto first = index > radius ? index - radius : 0;
        const auto last = std::min(size, index + radius + 1);
        samples[index] *= static_cast<float>((sums[last] - sums[first]) / (last - first));
    }
}

} // namespace

double fit_semantic_level(std::vector<float> & samples, double low_db, double high_db) {
    constexpr std::size_t frame = 960;
    std::vector<double> power(samples.size() / frame, 0.0);
    double loudest = 0.0;
    for (std::size_t index = 0; index < power.size(); ++index) {
        for (std::size_t sample = index * frame; sample < (index + 1) * frame; ++sample) {
            power[index] += static_cast<double>(samples[sample]) * samples[sample] / frame;
        }
        loudest = std::max(loudest, power[index]);
    }
    double sum = 0.0;
    std::size_t count = 0;
    for (const auto value : power) {
        if (value > loudest * 1.0e-4) {
            sum += value;
            ++count;
        }
    }
    if (count == 0) return 0.0;
    const double level = 10.0 * std::log10(sum / count);
    const double gain = std::clamp(level, low_db, high_db) - level;
    if (std::abs(gain) < 0.5) return 0.0;
    const auto scale = static_cast<float>(std::pow(10.0, gain / 20.0));
    float peak = 0.0F;
    for (auto & sample : samples) {
        sample *= scale;
        peak = std::max(peak, std::abs(sample));
    }
    if (peak > ceiling) limit_peaks(samples);
    return gain;
}

} // namespace yue2::mert2
