#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace yue2::audio {

constexpr std::int32_t transcription_sample_rate = 24000;

struct MonoAudio {
    std::vector<float> samples;
    std::int32_t sample_rate = 0;
};

struct PcmAudio {
    std::vector<float> interleaved_samples;
    std::int32_t sample_rate = 0;
    std::int32_t channels = 0;
};
// Preserve mono/stereo channels and amplitude for VAE encoding. WAV/FLAC.
PcmAudio read_audio_pcm(const std::filesystem::path &path);
// The same from a complete WAV or FLAC payload already in memory.
PcmAudio decode_audio_pcm(const std::uint8_t *bytes, std::size_t byte_count);

// Reads PCM16/24/32 or IEEE-float32/64 RIFF/WAVE, averages every channel, and
// preserves sample amplitude. It intentionally performs no peak normalization.
MonoAudio read_wav_mono(const std::filesystem::path & path);

// Decode a complete RIFF/WAVE payload already owned by a host or HTTP upload.
MonoAudio decode_wav_mono(const std::uint8_t * bytes, std::size_t byte_count);

// The container of an upload, by its magic bytes: "flac" or "wav". Anything
// that is not FLAC is treated as WAV, and the WAV decoder says if it is not.
const char * sniff_audio_container(const std::uint8_t * bytes, std::size_t byte_count);

struct AudioInfo {
    std::int32_t sample_rate = 0;
    std::int32_t channels = 0;
    std::uint64_t frames = 0;
};
// A WAV or FLAC payload's rate, channels and length from its headers, with
// the WAV checks decoding applies; no samples are decoded.
AudioInfo audio_info(const std::uint8_t * bytes, std::size_t byte_count);

// Decode an uploaded WAV or FLAC payload, whichever its magic bytes say, and
// average the channels exactly as decode_wav_mono does: a 16-bit FLAC decodes
// to the same samples its WAV would.
MonoAudio decode_audio_mono(const std::uint8_t * bytes, std::size_t byte_count);

std::vector<float> resample_sinc(
    const std::vector<float> & input,
    std::int32_t input_rate,
    std::int32_t output_rate);

// VAE target compatibility profile: zero-extended, centered polyphase FIR,
// Kaiser beta 5, half-length 10*max(up,down), preserving F32 amplitude.
std::vector<float> resample_vae(const std::vector<float> &input,
                               std::int32_t input_rate,std::int32_t output_rate);

MonoAudio read_wav_mono_24k(const std::filesystem::path & path);

// A WAV or FLAC file, whichever its magic bytes say, decoded like
// decode_audio_mono and resampled to 24 kHz like read_wav_mono_24k. A WAV
// gives exactly what read_wav_mono_24k gives.
MonoAudio read_audio_mono_24k(const std::filesystem::path & path);

// Writes interleaved IEEE-float32 PCM as a standard little-endian RIFF/WAVE.
// The function preserves model output amplitude and rejects non-finite samples.
void write_wav_float(
    const std::filesystem::path & path,
    const std::vector<float> & interleaved_samples,
    std::int32_t sample_rate,
    std::int32_t channels);

// Encode the same IEEE-float32 RIFF/WAVE representation entirely in memory.
std::vector<std::uint8_t> encode_wav_float(
    const std::vector<float> & interleaved_samples,
    std::int32_t sample_rate,
    std::int32_t channels);

} // namespace yue2::audio
