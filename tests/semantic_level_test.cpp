#include "yue2/mert2_frontend.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

using yue2::mert2::fit_semantic_level;

namespace {

std::vector<float> sine(double level_db, std::size_t samples = 48000) {
    std::vector<float> result(samples);
    const double amplitude = std::pow(10.0, level_db / 20.0) * std::sqrt(2.0);
    for (std::size_t index = 0; index < samples; ++index) {
        result[index] = static_cast<float>(amplitude * std::sin(index * 6.283185307179586 / 60.0));
    }
    return result;
}

float peak(const std::vector<float> & samples) {
    float result = 0.0F;
    for (const auto sample : samples) result = std::max(result, std::abs(sample));
    return result;
}

bool near(double actual, double expected, double tolerance = 0.01) {
    return std::abs(actual - expected) < tolerance;
}

} // namespace

int main() {
    // Inside the range, or within half a dB of it, nothing changes.
    for (const double level : {-16.0, -19.3, -12.7}) {
        auto samples = sine(level);
        const auto before = samples;
        assert(fit_semantic_level(samples, -19.0, -13.0) == 0.0);
        assert(samples == before);
    }
    // Outside it, one gain to the nearest edge.
    auto quiet = sine(-30.0);
    const auto original = quiet;
    assert(near(fit_semantic_level(quiet, -19.0, -13.0), 11.0));
    assert(near(quiet[15] / original[15], std::pow(10.0, 11.0 / 20.0)));
    auto loud = sine(-6.0);
    assert(near(fit_semantic_level(loud, -19.0, -13.0), -7.0));

    // Silence around the music does not count as quiet music.
    auto padded = sine(-16.0);
    padded.resize(padded.size() * 4, 0.0F);
    assert(fit_semantic_level(padded, -19.0, -13.0) == 0.0);

    // A peak raised over full scale is limited where it is, and only there.
    auto spiky = sine(-30.0);
    spiky[24000] = 0.9F;
    const double gain = fit_semantic_level(spiky, -19.0, -13.0);
    assert(gain > 9.0);
    assert(peak(spiky) <= 0.9801F && peak(spiky) > 0.9F);
    assert(near(spiky[15] / original[15], std::pow(10.0, gain / 20.0)));

    std::vector<float> silence(48000, 0.0F);
    assert(fit_semantic_level(silence, -19.0, -13.0) == 0.0);
    std::vector<float> empty;
    assert(fit_semantic_level(empty, -19.0, -13.0) == 0.0);
    return 0;
}
