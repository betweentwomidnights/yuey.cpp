#pragma once

#include "yue2/audio.h"
#include "yue2/vae.h"

#include <cstdint>

namespace yue2 {

// A real-audio continuation comes back with its opening rebuilt from semantic
// codes: the same music, but the model's rendering of it. Splicing puts the
// caller's own samples back over that opening and crossfades into the render
// where the source ends. Ported from sa3.cpp's splice_continuation_source,
// with the same names, defaults and degenerate cases.
struct ContinuationSpliceOptions {
    // Crossfade ending where the restored source stops. Equal power for
    // unrelated signals, as in sa3.cpp, easing to equal gain as they agree.
    double crossfade_seconds = 0.03;
    // Source left out before its end, so the render owns the handoff.
    double overlap_seconds = 0.2;
    // Scale the source to the RMS of the opening it replaces, within x0.25-4,
    // so the level does not step at the seam. A render held to the source's
    // latents is already at its level; false then returns the source exactly.
    bool gain_match = true;
};

struct ContinuationSpliceResult {
    bool applied = false;
    double end_seconds = 0.0;        // the source plays up to here
    double crossfade_seconds = 0.0;  // as applied
    double overlap_seconds = 0.0;    // as applied
    float source_gain = 1.0F;        // from gain_match
    float crossfade_correlation = 0.0F;  // source against render there, 0 to 1
    float output_gain = 1.0F;        // one gain on the whole take; 1 unless it peaked above full scale
};

// Where the source hands over to the render: overlap_seconds before the end of
// the opening, always leaving at least 50 ms of source. Latents held through
// the flow must reach this same point, or the splice lands on invented audio.
double continuation_handoff_seconds(double opening_seconds, double overlap_seconds);

// The source at another rate and channel count. Equal channel counts pass
// through, mono feeds every channel, and anything else is averaged to mono.
audio::PcmAudio conform_continuation_source(
    const audio::PcmAudio & source, std::int32_t sample_rate, std::int32_t channels);

// A tokenizer that fits loudness first (mert2::Encoder::semantic_tokens_24k)
// leaves the render louder than the source by the gain it used. This takes that
// gain back off the whole render, in place, before any splice. Raising a render
// stops at a peak of 0.98. Returns the factor applied.
float restore_continuation_level(DecodedAudio & render, double level_gain_db);

// Restores source over the opening of render, in place. opening_seconds is how
// much of the render rebuilds the source, its semantic prefix; the restored
// length is held to that, to the source and to the render. The source is first
// conformed to the render's rate and channels. A take that then peaks above
// full scale is brought to 0.98 by a single gain, so the seam cannot step.
//
// Not applied, with render untouched, when there is nothing to restore.
// Throws std::invalid_argument for malformed audio or options.
ContinuationSpliceResult splice_continuation_source(
    DecodedAudio & render,
    const audio::PcmAudio & source,
    double opening_seconds,
    const ContinuationSpliceOptions & options = {});

} // namespace yue2
