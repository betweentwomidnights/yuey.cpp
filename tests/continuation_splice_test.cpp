// The splice arithmetic alone, on constant buffers: the restored opening reads
// as the source's level, the untouched tail as the render's, and the crossfade
// as the two in known proportion.
#include "yue2/continuation_splice.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kRate = 1000;

yue2::DecodedAudio render(float value, std::size_t frames = 2000, int channels = 2) {
    yue2::DecodedAudio audio;
    audio.sample_rate = kRate;
    audio.channels = channels;
    audio.interleaved_samples.assign(frames * channels, value);
    return audio;
}

yue2::audio::PcmAudio source(float left, float right, std::size_t frames = 1000) {
    yue2::audio::PcmAudio audio{{}, kRate, 2};
    for (std::size_t frame = 0; frame < frames; ++frame) {
        audio.interleaved_samples.push_back(left);
        audio.interleaved_samples.push_back(right);
    }
    return audio;
}

bool near(double a, double b, double tolerance = 1e-5) { return std::abs(a - b) <= tolerance; }

template <class Call> bool rejected(Call call) {
    try { call(); } catch (const std::invalid_argument &) { return true; }
    return false;
}

} // namespace

// Taking a tokenizer's loudness fit back off a render.
void test_restore_level() {
    yue2::DecodedAudio render;
    render.sample_rate = 48000;
    render.channels = 2;
    render.interleaved_samples = {0.5F, -0.25F, 0.1F, 0.0F};
    const auto original = render.interleaved_samples;
    assert(yue2::restore_continuation_level(render, 0.0) == 1.0F);
    assert(render.interleaved_samples == original);
    // A quiet source was raised, so its render comes back down in full.
    assert(std::abs(yue2::restore_continuation_level(render, 20.0) - 0.1F) < 1.0e-6F);
    assert(std::abs(render.interleaved_samples[0] - 0.05F) < 1.0e-6F);
    // A loud one was lowered; raising its render stops short of full scale.
    render.interleaved_samples = original;
    assert(std::abs(yue2::restore_continuation_level(render, -20.0) - 1.96F) < 1.0e-5F);
    assert(std::abs(render.interleaved_samples[0] - 0.98F) < 1.0e-5F);
    // One already over it is not raised, and not lowered either.
    render.interleaved_samples = {1.2F, 0.0F};
    assert(yue2::restore_continuation_level(render, -6.0) == 1.0F);
}

int main() {
    test_restore_level();
    using yue2::splice_continuation_source;
    yue2::ContinuationSpliceOptions options;
    options.gain_match = false;

    {   // Source, equal-power crossfade, then the render exactly as it was.
        auto audio = render(0.25F);
        const auto result = splice_continuation_source(audio, source(0.5F, -0.5F), 1.0, options);
        assert(result.applied && near(result.end_seconds, 0.8) && near(result.crossfade_seconds, 0.03));
        assert(near(result.overlap_seconds, 0.2) && result.source_gain == 1.0F && result.output_gain == 1.0F);
        const auto & out = audio.interleaved_samples;
        for (std::size_t frame = 0; frame < 770; ++frame) {
            assert(out[2 * frame] == 0.5F && out[2 * frame + 1] == -0.5F);
        }
        const double turn = std::acos(-1.0) / 2.0;
        for (std::size_t step = 0; step < 30; ++step) {
            const double phase = turn * step / 29.0;
            assert(near(out[2 * (770 + step)], 0.5 * std::cos(phase) + 0.25 * std::sin(phase)));
            assert(near(out[2 * (770 + step) + 1], -0.5 * std::cos(phase) + 0.25 * std::sin(phase)));
        }
        for (std::size_t index = 1600; index < out.size(); ++index) assert(out[index] == 0.25F);
        assert(out.size() == 4000);
    }
    {   // A render that already repeats the source crosses over without a bump.
        auto audio = render(0.8F);
        const auto result = splice_continuation_source(audio, source(0.8F, 0.8F), 1.0, options);
        assert(near(result.crossfade_correlation, 1.0) && result.output_gain == 1.0F);
        for (const float sample : audio.interleaved_samples) assert(near(sample, 0.8));
        audio = render(-0.8F);
        assert(splice_continuation_source(audio, source(0.8F, 0.8F), 1.0, options).crossfade_correlation == 0.0F);
    }
    {   // The semantic prefix, the source and the render each bound the splice.
        auto audio = render(0.1F);
        assert(near(splice_continuation_source(audio, source(0.5F, 0.5F), 0.6, options).end_seconds, 0.4));
        audio = render(0.1F);
        assert(near(splice_continuation_source(audio, source(0.5F, 0.5F, 500), 9.0, options).end_seconds, 0.3));
        audio = render(0.1F, 400);
        assert(near(splice_continuation_source(audio, source(0.5F, 0.5F), 9.0, options).end_seconds, 0.2));
    }
    {   // A clip shorter than the overlap keeps 50 ms, with the crossfade held to half.
        auto audio = render(0.1F);
        const auto result = splice_continuation_source(audio, source(0.5F, 0.5F, 100), 0.1, options);
        assert(near(result.end_seconds, 0.05) && near(result.crossfade_seconds, 0.025));
        assert(audio.interleaved_samples[0] == 0.5F && audio.interleaved_samples[100] == 0.1F);
        assert(near(yue2::continuation_handoff_seconds(10.0, 0.2), 9.8));
        assert(near(yue2::continuation_handoff_seconds(0.02, 0.2), 0.02));
        assert(yue2::continuation_handoff_seconds(0.0, 0.2) == 0.0);
    }
    {   // Gain match takes the render's level, within x0.25-4, and skips silence.
        yue2::ContinuationSpliceOptions matched;
        auto audio = render(0.25F);
        assert(near(splice_continuation_source(audio, source(0.5F, 0.5F), 1.0, matched).source_gain, 0.5));
        assert(near(audio.interleaved_samples[0], 0.25));
        audio = render(0.001F);
        assert(splice_continuation_source(audio, source(0.5F, 0.5F), 1.0, matched).source_gain == 0.25F);
        audio = render(0.25F);
        assert(splice_continuation_source(audio, source(0.0F, 0.0F), 1.0, matched).source_gain == 1.0F);
        assert(audio.interleaved_samples[0] == 0.0F);
    }
    {   // One gain for the whole take when the source runs hotter than full scale.
        auto audio = render(0.5F);
        const auto result = splice_continuation_source(audio, source(2.0F, 2.0F), 1.0, options);
        assert(near(result.output_gain, 0.49));
        assert(near(audio.interleaved_samples.front(), 0.98) && near(audio.interleaved_samples.back(), 0.245));
    }
    {   // Mono feeds both channels; stereo averages into a mono render; rates conform.
        auto audio = render(0.1F);
        yue2::audio::PcmAudio mono{std::vector<float>(1000, 0.3F), kRate, 1};
        assert(splice_continuation_source(audio, mono, 1.0, options).applied);
        assert(audio.interleaved_samples[0] == 0.3F && audio.interleaved_samples[1] == 0.3F);
        audio = render(0.1F, 2000, 1);
        assert(splice_continuation_source(audio, source(0.6F, 0.2F), 1.0, options).applied);
        assert(near(audio.interleaved_samples[0], 0.4));
        audio = render(0.1F);
        auto half_rate = source(0.6F, 0.2F, 500);
        half_rate.sample_rate = kRate / 2;
        assert(near(splice_continuation_source(audio, half_rate, 1.0, options).end_seconds, 0.8));
        assert(near(audio.interleaved_samples[1000], 0.6, 1e-3) && near(audio.interleaved_samples[1001], 0.2, 1e-3));
    }
    {   // Nothing to restore leaves the render alone; malformed input is refused.
        auto audio = render(0.1F);
        assert(!splice_continuation_source(audio, source(0.5F, 0.5F), 0.0, options).applied);
        assert(!splice_continuation_source(audio, {{}, kRate, 2}, 1.0, options).applied);
        for (const float sample : audio.interleaved_samples) assert(sample == 0.1F);
        auto invalid = options;
        invalid.crossfade_seconds = -0.1;
        assert(rejected([&] { (void)splice_continuation_source(audio, source(0.5F, 0.5F), 1.0, invalid); }));
        assert(rejected([&] { (void)splice_continuation_source(audio, {{0.1F}, kRate, 0}, 1.0, options); }));
    }
    std::cout << "continuation splice: ok\n";
    return 0;
}
