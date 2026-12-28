// The score editor's transforms, on one small score: E flat major, a Vocal note
// tied across the barline, chords on Vocal, and a multi-bar rest on Ins.
#include "yue2/score_transform.h"

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

std::string score(const std::string & key, const std::string & tempo,
                  const std::string & vocal, const std::string & ins) {
    return "X:1\nL:1/32\nM:4/4\nK:" + key + "\nQ:1/4=" + tempo + "\n"
        "V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\n"
        "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\n"
        "% verse\n"
        "V: Vocal\n" + vocal + "\n"
        "V: Ins\n" + ins + "\n";
}

template <typename Call>
bool rejects(Call call) {
    try {
        (void)call();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

void check(const std::string & got, const std::string & expected) {
    if (got != expected) {
        std::printf("got:\n%s\nexpected:\n%s\n", got.c_str(), expected.c_str());
        std::fflush(stdout);
    }
    assert(got == expected);
}

} // namespace

int main() {
    // In E flat: e, f and g are Eb5, F5 and G5; E, is Eb3.
    const auto source = score("Eb", "100",
        "\"Eb\"e8 f8 g16-|\"Cm\"g16 z16|",
        "E,32|Z1|");

    // Tempo: only the Q: line moves.
    check(yue2::scale_abc_tempo(source, 0.5), score("Eb", "50",
        "\"Eb\"e8 f8 g16-|\"Cm\"g16 z16|", "E,32|Z1|"));
    check(yue2::scale_abc_tempo(source, 2.0), score("Eb", "200",
        "\"Eb\"e8 f8 g16-|\"Cm\"g16 z16|", "E,32|Z1|"));
    const auto quarter = yue2::scale_abc_tempo(yue2::scale_abc_tempo(source, 0.5), 0.5);
    assert(rejects([&] { return yue2::scale_abc_tempo(quarter, 0.5); }));  // 13 bpm
    assert(rejects([&] { return yue2::scale_abc_tempo(score("C", "300", "z32|", "z32|"), 2.0); }));

    // Keep the two voices and cross-bar tie, including a short chorus bar
    // in 3/4. The tempo compensates for the change in total score ticks.
    const auto mixed = score("Cm", "120",
        "\"Cm\"=g8=g8=f8^d4=g4-|\nM:3/4\n\"Fm7\"=g24|",
        "Z|\nM:3/4\nZ|");
    const auto compound = yue2::rephrase_abc_6_8(mixed);
    assert(compound.find("M:6/8\n") != std::string::npos);
    assert(compound.find("Q:1/4=103\n") != std::string::npos);
    assert(compound.find("\"Cm\"=g4=g2 =f2_e2=g2-|\n\"Fm7\"=g12|") != std::string::npos);
    assert(compound.find("M:3/4") == std::string::npos);
    assert(yue2::rephrase_abc_6_8(compound) == compound);
    auto mislabelled = mixed;
    mislabelled.replace(mislabelled.find("M:4/4"), 5, "M:6/8");
    assert(yue2::rephrase_abc_6_8(mislabelled) == compound);
    auto odd = score("C", "120", "z28|", "z28|");
    odd.replace(odd.find("M:4/4"), 5, "M:7/8");
    assert(rejects([&] { return yue2::rephrase_abc_6_8(odd); }));
    assert(rejects([&] { return yue2::rephrase_abc_6_8(score("C", "120", "Z4097|", "Z4097|")); }));

    // Up a whole tone: E flat major becomes F major, and so do its chords.
    check(yue2::transpose_abc(source, 2), score("F", "100",
        "\"F\"=f8=g8=a16-|\"Dm\"=a16z16|",
        "=F,32|Z1|"));
    // Up a semitone: the key is spelled E, the chord C#m, the notes in sharps.
    check(yue2::transpose_abc(source, 1), score("E", "100",
        "\"E\"=e8^f8^g16-|\"C#m\"^g16z16|",
        "=E,32|Z1|"));
    // A whole octave leaves the key and chords alone and moves only notes.
    check(yue2::transpose_abc(source, 12), score("Eb", "100",
        "\"Eb\"_e'8=f'8=g'16-|\"Cm\"=g'16z16|",
        "_E32|Z1|"));
    // Down again lands on the same notes, spelled explicitly, and on chord
    // symbols in sharps, as SheetSage2 writes them: Eb comes back as D#.
    check(yue2::transpose_abc(yue2::transpose_abc(source, 2), -2), score("Eb", "100",
        "\"D#\"_e8=f8=g16-|\"Cm\"=g16z16|",
        "_E,32|Z1|"));
    assert(yue2::transpose_abc(source, 0) == source);
    assert(rejects([&] { return yue2::transpose_abc(source, 25); }));
    assert(rejects([&] {
        return yue2::transpose_abc(score("C", "100", "c''''32|", "z32|"), 12);
    }));

    // Swap: the bass is sung and the melody played; chords stay on Vocal, and
    // the melody's tie into the second bar opens the Ins multi-bar rest.
    check(yue2::swap_abc_lanes(source), score("Eb", "100",
        "\"Eb\"_E,32|\"Cm\"z32|",
        "_e8=f8=g16-|=g16z16|"));
    const auto silent = score("C", "100", "\"C\"z32|", "Z1|");
    assert(yue2::swap_abc_lanes(silent) == silent);

    // Drop chords: nothing else in the bar moves, spacing included.
    check(yue2::drop_abc_chords(source), score("Eb", "100",
        "e8 f8 g16-|g16 z16|",
        "E,32|Z1|"));
    const auto chordless = yue2::drop_abc_chords(source);
    assert(yue2::drop_abc_chords(chordless) == chordless);

    assert(rejects([&] { return yue2::drop_abc_chords("X:1\nM:4/4\nK:C\nC4|\n"); }));

    // Read as upstream's ABC tools read the dialect. A tie's unmarked
    // continuation keeps the tied accidental across the barline: one F#.
    const auto tied = score("C", "100", "z16^F16-|F32|", "z32|z32|");
    check(yue2::transpose_abc(tied, 2), score("D", "100", "z16^G16-|^G32|", "z32|z32|"));
    // A bar's accidental reaches its letter in every octave: both are F#.
    check(yue2::swap_abc_lanes(score("C", "100", "^F8f8z16|", "z32|")),
          score("C", "100", "z32|", "^F8^f8z16|"));

    // What the dialect leaves out is refused by name.
    const auto message = [](auto call) -> std::string {
        try {
            (void)call();
        } catch (const std::invalid_argument & error) {
            return error.what();
        }
        return {};
    };
    const auto third = score("C", "100", "z32|", "z32|") + "V: Bass\nz32|\n";
    assert(message([&] { return yue2::swap_abc_lanes(third); }).find("V: Bass") != std::string::npos);
    assert(message([&] { return yue2::swap_abc_lanes(score("C", "100", "[ceg]32|", "z32|")); })
               .find("stacked notes like [ceg]") != std::string::npos);
    assert(message([&] { return yue2::swap_abc_lanes(score("C", "100", "c32|]", "z32|]")); })
               .find("|]") != std::string::npos);
    const auto lyrics = score("C", "100", "c32|", "z32|") + "w: la\n";
    assert(message([&] { return yue2::swap_abc_lanes(lyrics); }).find("w:") != std::string::npos);

    // One long section: every bar used to scan the whole lane.
    std::string vocal, ins;
    for (int bar = 0; bar < 20000; ++bar) {
        vocal += "\"C\"c8d8e8f8|";
        ins += "C,16-C,16|";
    }
    const auto long_score = score("C", "100", vocal, ins);
    (void)yue2::transpose_abc(long_score, 1);
    (void)yue2::swap_abc_lanes(long_score);
    return 0;
}
