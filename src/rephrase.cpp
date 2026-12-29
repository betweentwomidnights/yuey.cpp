#include "abc_score.h"
#include "yue2/score_transform.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <locale>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace yue2 {
namespace {

using Tick = std::uint64_t;
using Timing = std::map<Tick, Tick>;
constexpr Tick whole = abc::kWholeTicks;
constexpr Tick compound_bar = whole * 3 / 4;
constexpr std::size_t max_bars = 4096;

// One rephrasing: full bars of `from` become bars of `to`, two beats in each.
struct Change {
    const char* from;
    const char* to;
    Tick from_bar, to_bar;
    int sixteenths;       // in a `to` bar
    const char* accepts;  // what to say about any other bar
};
constexpr Change to_6_8{"4/4", "6/8", whole, compound_bar, 12,
                        "use 4/4 or 3/4 bars, with an optional opening pickup"};
constexpr Change to_4_4{"6/8", "4/4", compound_bar, whole, 16,
                        "use 6/8, 3/4 or 4/4 bars, with an optional opening pickup"};

std::string join_lines(const std::vector<std::string>& lines) {
    std::string out;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (i) out += '\n';
        out += lines[i];
    }
    return out;
}

double quarter_bpm(const std::string& field) {
    double numerator = 0, denominator = 0, bpm = 0;
    char slash = 0, equal = 0;
    std::istringstream input(field);
    input.imbue(std::locale::classic());
    if (!(input >> numerator >> slash >> denominator >> equal >> bpm) ||
        slash != '/' || equal != '=' || numerator <= 0 || denominator <= 0 || bpm <= 0 ||
        !(input >> std::ws).eof() || !std::isfinite(4 * numerator / denominator * bpm)) {
        throw std::invalid_argument("use a tempo such as Q:1/4=120");
    }
    return 4 * numerator / denominator * bpm;
}

std::vector<Tick> bar_ends(const abc::Voice& voice) {
    std::vector<Tick> ends;
    for (const auto& segment : voice.segments) {
        if (segment.bar_ends.back() != segment.end)
            throw std::invalid_argument("put full-bar rests in their own bars");
        ends.insert(ends.end(), segment.bar_ends.begin(), segment.bar_ends.end());
    }
    return ends;
}

std::vector<Tick> event_times(const abc::Parsed& score) {
    std::vector<Tick> times;
    for (const auto& voice : score.voices) {
        for (const auto& note : voice.notes) {
            times.push_back(note.begin);
            times.push_back(note.end);
        }
        for (const auto& segment : voice.segments) {
            for (const auto& mark : segment.marks) {
                if (mark.text.rfind("[Q:", 0) == 0 || mark.text.rfind("[L:", 0) == 0)
                    throw std::invalid_argument("rephrasing requires one tempo and one ABC unit length");
                times.push_back(mark.tick);
            }
        }
    }
    std::sort(times.begin(), times.end());
    times.erase(std::unique(times.begin(), times.end()), times.end());
    return times;
}

// Give a straight pair of quarter notes a long-short shape. If rapid edges
// come late in the beat, leave them more room. A busy beat uses swung eighths.
std::array<int, 5> beat_shape(const std::vector<Tick>& offsets, Tick begin) {
    const auto has_edge_inside = [&](Tick from, Tick to) {
        const auto first = std::upper_bound(offsets.begin(), offsets.end(), from);
        return first != offsets.end() && *first < to;
    };
    if (!has_edge_inside(begin + whole / 4, begin + whole / 2)) return {0, 2, 4, 5, 6};
    if (!has_edge_inside(begin, begin + whole / 4)) return {0, 1, 2, 4, 6};
    return {0, 2, 3, 5, 6};
}

// The other way, a dotted-quarter beat came from one of those three shapes. Use
// the one that puts the most edges on eighths, so rephrasing there and back
// returns the usual rhythms. Gives the edge's place in sixteenths of a half note.
double straight_position(const std::vector<Tick>& offsets, Tick begin, Tick offset) {
    constexpr std::array<std::array<int, 5>, 3> shapes{{{0, 2, 4, 5, 6}, {0, 2, 3, 5, 6}, {0, 1, 2, 4, 6}}};
    const auto eighths = [&](const std::array<int, 5>& shape, Tick at) {
        const double sixteenths = double(at - begin) / (whole / 16);
        std::size_t i = 0;
        while (i < 3 && sixteenths >= shape[i + 1]) ++i;
        return i + (sixteenths - shape[i]) / (shape[i + 1] - shape[i]);
    };
    const auto* best = &shapes[0];
    double best_cost = std::numeric_limits<double>::infinity();
    for (const auto& shape : shapes) {
        double cost = 0;
        for (const auto at : offsets) {
            if (at <= begin || at >= begin + compound_bar / 2) continue;
            const double place = eighths(shape, at);
            cost += std::abs(place - std::round(place));
        }
        if (cost + 1e-9 < best_cost) {
            best_cost = cost;
            best = &shape;
        }
    }
    return 2 * eighths(*best, offset);
}

// Find the nearest ordered positions jointly for both voices. Strict ordering
// preserves short notes and rests even when several edges want the same slot.
std::vector<int> place_bar(const std::vector<Tick>& offsets, Tick length, int slots, const Change& change) {
    const bool full = length == change.from_bar;
    const int first_slot = length < compound_bar
        ? slots - std::max(1, static_cast<int>(std::lround(slots * double(length) / change.from_bar)))
        : 0;
    const auto infinity = std::numeric_limits<double>::infinity();
    std::vector<double> previous(slots + 1, infinity);
    previous[first_slot] = 0;
    std::vector<std::vector<int>> parent(offsets.size(), std::vector<int>(slots + 1, -1));
    const std::array shapes{beat_shape(offsets, 0), beat_shape(offsets, whole / 2)};
    for (std::size_t i = 1; i < offsets.size(); ++i) {
        const auto offset = offsets[i];
        double ideal = first_slot + (slots - first_slot) * (double(offset) / length);
        if (full && offset < length && change.from_bar == compound_bar) {
            const int beat = offset < length / 2 ? 0 : 1;
            ideal = slots * (8 * beat + straight_position(offsets, beat * (length / 2), offset)) / 16;
        } else if (full && offset < length) {
            const auto eighth = offset / (whole / 8);
            const auto& shape = shapes[eighth / 4];
            const auto index = eighth % 4;
            const double fraction = double(offset % (whole / 8)) / (whole / 8);
            const double sixteenths = 6 * (eighth / 4) + shape[index] +
                (shape[index + 1] - shape[index]) * fraction;
            ideal = slots * sixteenths / 12;
        }
        const int anchor = offset == length ? slots : full && offset == length / 2 ? slots / 2 : -1;
        std::vector<double> cost(slots + 1, infinity);
        int best = 0;
        for (int slot = 1; slot <= slots; ++slot) {
            if (previous[slot - 1] < previous[best]) best = slot - 1;
            if (!std::isfinite(previous[best]) || (anchor >= 0 && slot != anchor)) continue;
            const double distance = change.sixteenths * (slot - ideal) / slots;
            const double off_sixteenth = slot % (slots / change.sixteenths) ? 0.28 : 0;
            cost[slot] = previous[best] + distance * distance + off_sixteenth;
            parent[i][slot] = best;
        }
        previous = std::move(cost);
    }
    if (!std::isfinite(previous[slots])) return {};
    std::vector<int> positions(offsets.size());
    positions.back() = slots;
    for (std::size_t i = positions.size() - 1; i > 0; --i)
        positions[i - 1] = parent[i][positions[i]];
    return positions;
}

Timing rephrase_times(const std::vector<Tick>& ends, const std::vector<Tick>& events, int slots,
                      const Change& change) {
    Timing timing;
    auto event = events.begin();
    Tick begin = 0;
    for (std::size_t bar = 0; bar < ends.size(); ++bar) {
        const Tick end = ends[bar];
        const Tick length = end - begin;
        std::vector<Tick> offsets{0};
        while (event != events.end() && *event < end) {
            if (*event > begin) offsets.push_back(*event - begin);
            ++event;
        }
        if (length == change.from_bar)
            offsets.insert(std::lower_bound(offsets.begin(), offsets.end(), length / 2), length / 2);
        offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());
        offsets.push_back(length);
        auto positions = place_bar(offsets, length, slots, change);
        if (positions.empty()) return {};
        for (std::size_t i = 0; i < offsets.size(); ++i)
            timing[begin + offsets[i]] = bar * change.to_bar + positions[i] * (change.to_bar / slots);
        begin = end;
    }
    return timing;
}

// 3/4 becomes 4/4 at the same tempo by holding the last beat twice as long. Bars
// of 4/4 among them stay as they are.
Timing hold_times(const std::vector<Tick>& ends, const std::vector<Tick>& events, std::size_t pickup) {
    Timing timing;
    std::size_t bar = 0;
    for (const auto tick : events) {
        while (bar < ends.size() && tick >= ends[bar]) ++bar;
        if (bar == ends.size()) {
            timing[tick] = whole * bar;
            break;
        }
        // A pickup sits at the end of a bar like the next one.
        const Tick length = bar < pickup ? ends[1] - ends[0] : ends[bar] - (bar ? ends[bar - 1] : 0);
        const Tick at = tick + length - ends[bar];
        timing[tick] = whole * bar + (length == whole || at <= whole / 2 ? at : 2 * at - whole / 2);
    }
    return timing;
}

void rewrite_voice(const abc::Voice& voice, const Timing& timing, Tick unit, const Change& change,
                   std::vector<std::vector<std::string>>& music) {
    auto notes = voice.notes;
    for (auto& note : notes) {
        note.begin = timing.at(note.begin);
        note.end = timing.at(note.end);
    }
    Tick end = 0;
    for (auto segment : voice.segments) {
        segment.begin = end;
        for (auto& bar_end : segment.bar_ends) {
            end += change.to_bar;
            bar_end = end;
        }
        segment.end = end;
        for (auto& mark : segment.marks) mark.tick = timing.at(mark.tick);
        auto& text = music[segment.line][segment.index];
        text = abc::write_bars(segment, notes, unit, segment.key,
                               change.to_bar == compound_bar ? compound_bar / 2 : 0);
        for (const auto& mark : segment.marks)
            if (mark.tick == segment.end) text += mark.text;
    }
}

std::string rephrase(const std::string& score, const Change& change) {
    auto lines = abc::split_lines(score);
    std::size_t meter = lines.size(), unit = lines.size(), tempo = lines.size();
    std::vector<std::size_t> body_meters;
    bool in_body = false, already = true;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto line = abc::trim(lines[i]);
        in_body = in_body || line == "V: Vocal" || line == "V: Ins";
        if (line.rfind("M:", 0) == 0) {
            already = already && abc::trim(line.substr(2)) == change.to;
            if (in_body) body_meters.push_back(i);
            else if (meter == lines.size()) meter = i;
            else throw std::invalid_argument("use one M: header before the voice blocks");
        }
        if (line.rfind("Q:", 0) == 0 || line.rfind("L:", 0) == 0) {
            auto& field = line[0] == 'Q' ? tempo : unit;
            if (in_body || field != lines.size())
                throw std::invalid_argument("rephrasing requires one tempo and one ABC unit length");
            field = i;
        }
    }
    if (meter == lines.size() || unit == lines.size() || tempo == lines.size())
        throw std::invalid_argument("the score needs M:, L: and Q: headers");
    const double bpm = quarter_bpm(abc::trim(lines[tempo]).substr(2));
    abc::Parsed parsed;
    bool repaired = false;
    try {
        parsed = abc::parse(score, max_bars);
    } catch (const std::invalid_argument& error) {
        // A common first attempt changes only the header, leaving the bars as they were.
        // Accept the correction only when the entire score parses under it.
        if (abc::trim(abc::trim(lines[meter]).substr(2)) != change.to ||
            std::string_view(error.what()) != "ABC bar does not fill its meter") throw;
        lines[meter] = std::string("M:") + change.from;
        parsed = abc::parse(join_lines(lines), max_bars);
        repaired = true;
    }
    if (already && !repaired) return score;

    const auto ends = bar_ends(parsed.voices[0]);
    if (ends != bar_ends(parsed.voices[1]))
        throw std::invalid_argument("align the Vocal and Ins barlines before rephrasing");
    // An opening bar shorter than any full one is a pickup. It fills out to a
    // bar with rests, and says nothing about the tempo.
    const std::size_t pickup = ends[0] < compound_bar ? 1 : 0;
    const Tick opening = pickup ? ends[0] : 0;
    Tick begin = opening;
    auto meter_change = parsed.meters.begin();
    already = ends.size() > pickup;
    bool fits = true, holds = change.to_bar == whole;
    std::string misfit;  // the first bar this edit can't take
    for (std::size_t bar = pickup; bar < ends.size(); ++bar) {
        while (std::next(meter_change) != parsed.meters.end() && std::next(meter_change)->tick <= begin) ++meter_change;
        const auto name = std::to_string(meter_change->numerator) + "/" + std::to_string(meter_change->denominator);
        const Tick length = ends[bar] - begin;
        already = already && name == change.to;
        // A 3/4 bar is as long as a 6/8 one, but has no two beats to straighten.
        const bool fit = change.from_bar == whole ? length == whole || length == compound_bar : name == change.from;
        const bool hold = name == "3/4" || name == "4/4";
        fits = fits && fit;
        holds = holds && hold;
        if (misfit.empty() && !fit && !(change.to_bar == whole && hold))
            misfit = "bar " + std::to_string(bar + 1) + " is " + name + "; ";
        begin = ends[bar];
    }
    if (already) return score;
    if (!fits && !holds) throw std::invalid_argument(misfit + change.accepts);

    const auto events = event_times(parsed);
    Timing timing;
    int slots = 2 * change.sixteenths;
    if (holds) {
        timing = hold_times(ends, events, pickup);
        Tick step = whole / 16;
        for (const auto& [from, to] : timing) step = std::gcd(step, to);
        slots = static_cast<int>(whole / step);
    }
    for (; !holds && slots <= 16 * change.sixteenths; slots *= 2) {
        timing = rephrase_times(ends, events, slots, change);
        if (!timing.empty()) break;
    }
    if (timing.empty()) throw std::invalid_argument("too many separate note or chord edges in one bar");

    Tick unit_ticks = change.to_bar / slots;
    if (std::all_of(timing.begin(), timing.end(), [](const auto& entry) { return entry.second % (whole / 16) == 0; }))
        unit_ticks = whole / 16;
    lines[meter] = std::string("M:") + change.to;
    lines[unit] = "L:1/" + std::to_string(whole / unit_ticks);
    double target_bpm = holds ? bpm : ends.size() > pickup
        ? bpm * change.to_bar * (ends.size() - pickup) / (ends.back() - opening)
        : bpm * change.to_bar / change.from_bar;
    target_bpm = std::round(target_bpm);
    if (!std::isfinite(target_bpm) || target_bpm < 4 || target_bpm > 1000)
        throw std::invalid_argument("the rephrased tempo is out of range");
    lines[tempo] = "Q:1/4=" + std::to_string(static_cast<int>(target_bpm));

    auto music = parsed.line_segments;
    for (const auto& voice : parsed.voices) rewrite_voice(voice, timing, unit_ticks, change, music);
    std::vector<std::string> output_lines;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (std::binary_search(body_meters.begin(), body_meters.end(), i)) continue;
        if (!music[i].empty()) {
            lines[i].clear();
            for (const auto& bar : music[i]) lines[i] += bar + '|';
        }
        output_lines.push_back(std::move(lines[i]));
    }
    auto output = join_lines(output_lines);
    (void)abc::parse(output, max_bars);
    return output;
}

} // namespace

std::string rephrase_abc_6_8(const std::string& score) { return rephrase(score, to_6_8); }
std::string rephrase_abc_4_4(const std::string& score) { return rephrase(score, to_4_4); }

} // namespace yue2
