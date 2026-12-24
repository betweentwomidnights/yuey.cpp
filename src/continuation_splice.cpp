#include "yue2/continuation_splice.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace yue2 {
namespace {

// Real source always kept, so an overlap longer than a very short clip still
// leaves some of it.
constexpr double kMinimumSourceSeconds = 0.05;
constexpr float kPeakTarget = 0.98F;

bool in_range(double value, double maximum) {
    return std::isfinite(value) && value >= 0.0 && value <= maximum;
}

void check_source(const audio::PcmAudio & source) {
    if (source.channels < 1 || source.sample_rate < 1 ||
        source.interleaved_samples.size() % static_cast<std::size_t>(source.channels) != 0) {
        throw std::invalid_argument("continuation splice: invalid source audio");
    }
}

} // namespace

double continuation_handoff_seconds(double opening_seconds, double overlap_seconds) {
    if (!std::isfinite(opening_seconds) || opening_seconds <= 0.0) return 0.0;
    return std::max(std::min(kMinimumSourceSeconds, opening_seconds), opening_seconds - overlap_seconds);
}

audio::PcmAudio conform_continuation_source(
    const audio::PcmAudio & source, std::int32_t sample_rate, std::int32_t channels) {
    check_source(source);
    if (sample_rate < 1 || channels < 1) {
        throw std::invalid_argument("continuation splice: invalid output format");
    }
    if (source.interleaved_samples.empty() ||
        (source.sample_rate == sample_rate && source.channels == channels)) {
        return source;
    }
    const auto source_channels = static_cast<std::size_t>(source.channels);
    const auto output_channels = static_cast<std::size_t>(channels);
    const auto source_frames = source.interleaved_samples.size() / source_channels;
    const bool direct = source.channels == channels;
    audio::PcmAudio output;
    output.sample_rate = sample_rate;
    output.channels = channels;
    for (std::size_t plane = 0; plane < (direct ? output_channels : 1); ++plane) {
        std::vector<float> samples(source_frames);
        for (std::size_t frame = 0; frame < source_frames; ++frame) {
            const auto * values = source.interleaved_samples.data() + frame * source_channels;
            double value = 0.0;
            if (direct) {
                value = values[plane];
            } else {
                for (std::size_t channel = 0; channel < source_channels; ++channel) value += values[channel];
                value /= static_cast<double>(source_channels);
            }
            samples[frame] = static_cast<float>(value);
        }
        samples = audio::resample_sinc(samples, source.sample_rate, sample_rate);
        output.interleaved_samples.resize(samples.size() * output_channels);
        for (std::size_t frame = 0; frame < samples.size(); ++frame) {
            for (std::size_t channel = direct ? plane : 0;
                 channel < (direct ? plane + 1 : output_channels); ++channel) {
                output.interleaved_samples[frame * output_channels + channel] = samples[frame];
            }
        }
    }
    return output;
}

float restore_continuation_level(DecodedAudio & render, double level_gain_db) {
    if (!std::isfinite(level_gain_db)) {
        throw std::invalid_argument("tokenizer level gain must be finite");
    }
    if (level_gain_db == 0.0) return 1.0F;
    auto gain = static_cast<float>(std::pow(10.0, -level_gain_db / 20.0));
    if (gain > 1.0F) {
        float peak = 0.0F;
        for (const float sample : render.interleaved_samples) peak = std::max(peak, std::abs(sample));
        if (peak * gain > kPeakTarget) gain = std::max(1.0F, kPeakTarget / peak);
    }
    for (float & sample : render.interleaved_samples) sample *= gain;
    return gain;
}

ContinuationSpliceResult splice_continuation_source(
    DecodedAudio & render,
    const audio::PcmAudio & source,
    double opening_seconds,
    const ContinuationSpliceOptions & options) {
    if (render.channels < 1 || render.sample_rate < 1 ||
        render.interleaved_samples.size() % static_cast<std::size_t>(render.channels) != 0) {
        throw std::invalid_argument("continuation splice: invalid render");
    }
    check_source(source);
    if (!in_range(options.crossfade_seconds, 1.0) || !in_range(options.overlap_seconds, 10.0)) {
        throw std::invalid_argument(
            "continuation splice: crossfade must be 0 to 1 second and overlap 0 to 10");
    }
    ContinuationSpliceResult result;
    if (render.interleaved_samples.empty() || source.interleaved_samples.empty() ||
        !std::isfinite(opening_seconds) || opening_seconds <= 0.0) {
        return result;
    }

    const auto channels = static_cast<std::size_t>(render.channels);
    const double rate = render.sample_rate;
    const auto conformed = conform_continuation_source(source, render.sample_rate, render.channels);
    const auto & restored = conformed.interleaved_samples;
    const auto available = std::min({
        static_cast<std::int64_t>(restored.size() / channels),
        static_cast<std::int64_t>(render.interleaved_samples.size() / channels),
        static_cast<std::int64_t>(std::llround(std::min(opening_seconds, 1.0e6) * rate))});
    const auto end = std::llround(continuation_handoff_seconds(
        static_cast<double>(available) / rate, options.overlap_seconds) * rate);
    if (end <= 0) return result;
    const auto crossfade = std::min<std::int64_t>(
        std::llround(options.crossfade_seconds * rate), end / 2);
    const auto hard_end = end - crossfade;
    auto & output = render.interleaved_samples;

    if (options.gain_match) {
        double source_energy = 0.0;
        double render_energy = 0.0;
        for (std::size_t channel = 0; channel < channels; ++channel) {
            for (std::int64_t frame = 0; frame < end; ++frame) {
                const auto index = static_cast<std::size_t>(frame) * channels + channel;
                const double original = restored[index];
                const double rebuilt = output[index];
                source_energy += original * original;
                render_energy += rebuilt * rebuilt;
            }
        }
        const double count = static_cast<double>(end) * static_cast<double>(channels);
        const double source_rms = std::sqrt(source_energy / count);
        const double render_rms = std::sqrt(render_energy / count);
        // A silent side has no level to match.
        if (source_rms > 1e-6 && render_rms > 1e-6) {
            result.source_gain = static_cast<float>(std::clamp(render_rms / source_rms, 0.25, 4.0));
        }
    }

    // Equal power is right for unrelated signals. A render held to the source's
    // latents nearly repeats it, and the same curve would then bump the seam by
    // up to 3 dB, so the curve is divided by the level the two really sum to.
    double cross = 0.0;
    double source_fade_energy = 0.0;
    double render_fade_energy = 0.0;
    for (auto index = static_cast<std::size_t>(hard_end) * channels;
         index < static_cast<std::size_t>(end) * channels; ++index) {
        const double original = restored[index];
        const double rebuilt = output[index];
        cross += original * rebuilt;
        source_fade_energy += original * original;
        render_fade_energy += rebuilt * rebuilt;
    }
    const double fade_energy = std::sqrt(source_fade_energy * render_fade_energy);
    const double correlation = fade_energy > 1e-12 ? std::clamp(cross / fade_energy, 0.0, 1.0) : 0.0;
    result.crossfade_correlation = static_cast<float>(correlation);

    const double quarter_turn = std::acos(-1.0) / 2.0;
    for (std::size_t channel = 0; channel < channels; ++channel) {
        for (std::int64_t frame = 0; frame < hard_end; ++frame) {
            const auto index = static_cast<std::size_t>(frame) * channels + channel;
            output[index] = restored[index] * result.source_gain;
        }
        // One frame of crossfade would be pure source at phase 0; the render's
        // sample stands instead, as in sa3.cpp.
        for (std::int64_t step = 0; crossfade > 1 && step < crossfade; ++step) {
            const double phase = quarter_turn * static_cast<double>(step) / static_cast<double>(crossfade - 1);
            const double fade_out = std::cos(phase);
            const double fade_in = std::sin(phase);
            const double level = std::sqrt(1.0 + 2.0 * correlation * fade_out * fade_in);
            const auto index = static_cast<std::size_t>(hard_end + step) * channels + channel;
            output[index] = static_cast<float>(
                (restored[index] * result.source_gain * fade_out + output[index] * fade_in) / level);
        }
    }

    float peak = 0.0F;
    for (const float sample : output) peak = std::max(peak, std::abs(sample));
    if (peak > 1.0F) {
        result.output_gain = kPeakTarget / peak;
        for (float & sample : output) sample *= result.output_gain;
    }
    result.applied = true;
    result.end_seconds = static_cast<double>(end) / rate;
    result.crossfade_seconds = static_cast<double>(crossfade) / rate;
    result.overlap_seconds = static_cast<double>(available - end) / rate;
    return result;
}

} // namespace yue2
