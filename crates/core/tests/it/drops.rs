//! Drops, through the public API, against synthesised arrangements at 128 BPM whose drops are known by
//! construction (bass and kick enter after a stretch without them) and decoys that must give none.

// bar and sample counts in these tests stay far below 2^52
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::collections::BTreeMap;

use bullterrier_audio::formats::Bundle;
use bullterrier_audio::{Error, Sound, Structure, StructureParts};

use crate::common::Outcome;
use crate::common::arrangement::{
    BAR, BEAT, Bass, BassFadeIn, HalfTimeKick, Hats, Kick, OffbeatHats, Pad, Part, Pulse, PumpedBass, RATE, Riser,
    arrangement, full, top,
};
use crate::common::{clicks, sine};

/// A sound and the bars (of `BAR` seconds) at which its drops are.
struct Case {
    id: &'static str,
    sound: Sound,
    truth: Vec<usize>,
}

fn case(id: &'static str, bars: usize, parts: &[Vec<Part>], truth: &[usize]) -> Case {
    Case {
        id,
        sound: arrangement(bars, &parts.concat()),
        truth: truth.to_vec(),
    }
}

/// Bars `from..to` silent in a song of `bars`: hats and pad play outside them.
fn with_gap(bars: usize, from: usize, to: usize) -> Vec<Part> {
    vec![
        (0, from, Hats(0.2)),
        (0, from, Pad(0.05)),
        (to, bars, Hats(0.2)),
        (to, bars, Pad(0.05)),
    ]
}

/// 24 bars: off-beat hats, and from bar 8 (beat 32) a bass burst on every beat. `lead` whole beats of the same hats
/// are put in front, so the first accent falls on beat `lead + 1` of the first bar (or nowhere, `accent` off).
fn burst_song(lead: usize, accent: bool) -> Sound {
    let song = arrangement(24, &[(0, 24, OffbeatHats(0.3)), (8, 24, Pulse(0.5, accent))]);
    let samples = &song.samples()[0];
    let ahead = (lead as f64 * BEAT * f64::from(RATE)).round() as usize;
    let mut shifted = samples[..ahead].to_vec();
    shifted.extend_from_slice(samples);
    Sound::from_samples(vec![shifted], RATE).unwrap_or_else(|e| unreachable!("{e}"))
}

/// The positives and the decoys. The id states the rule.
#[expect(clippy::too_many_lines, reason = "one table: each case beside its expectation")]
fn cases() -> Vec<Case> {
    vec![
        case(
            "p1_bass_and_kick_enter_after_8_bars_without",
            24,
            &[top(24), full(8, 24)],
            &[8],
        ),
        case(
            "p2_enter_after_a_long_intro_and_a_2_bar_silence",
            28,
            &[with_gap(28, 16, 18), full(18, 28)],
            &[18],
        ),
        case(
            "p3_a_second_drop_after_a_4_bar_break",
            28,
            &[top(28), full(8, 16), full(20, 28)],
            &[8, 20],
        ),
        case(
            // the kick plays through the breakdown (5 of 64 bars, under a tenth of the song, so the song's 10th
            // percentile lies above it), and the bass it returns with is ducked on every beat
            "p4_a_pumped_bass_returns_after_a_short_breakdown_under_a_steady_kick",
            64,
            &[
                top(64),
                vec![(0, 64, Kick), (0, 20, PumpedBass(0.4)), (25, 64, PumpedBass(0.4))],
            ],
            &[25],
        ),
        case(
            "p5_a_pumped_bass_and_kick_enter_after_8_bars_without",
            24,
            &[top(24), vec![(8, 24, Kick), (8, 24, PumpedBass(0.4))]],
            &[8],
        ),
        case(
            "n1_a_noise_riser_without_bass_is_no_drop",
            24,
            &[top(24), vec![(8, 16, Riser(0.5))]],
            &[],
        ),
        case(
            "n2_bass_fading_in_over_8_bars_under_a_kick_is_no_drop",
            24,
            &[
                top(24),
                vec![(0, 24, Kick), (8, 16, BassFadeIn(0.4)), (16, 24, Bass(0.4))],
            ],
            &[],
        ),
        case(
            "n2b_bass_fading_in_over_2_bars_under_a_kick_is_no_drop",
            24,
            &[
                top(24),
                vec![(0, 24, Kick), (8, 10, BassFadeIn(0.4)), (10, 24, Bass(0.4))],
            ],
            &[],
        ),
        case(
            "n9_a_6_decibel_step_in_a_faint_bass_is_no_drop",
            24,
            &[top(24), vec![(0, 24, Bass(0.02)), (8, 24, Bass(0.02))]],
            &[],
        ),
        case(
            "n3_bass_and_kick_throughout_is_no_drop",
            24,
            &[top(24), full(0, 24)],
            &[],
        ),
        case(
            "n4_a_steady_bass_note_is_no_drop",
            24,
            &[top(24), vec![(0, 24, Bass(0.4))]],
            &[],
        ),
        case(
            "n5_a_half_time_kick_on_a_sounding_bass_is_no_drop",
            24,
            &[top(24), vec![(0, 24, Bass(0.4)), (8, 24, HalfTimeKick)]],
            &[],
        ),
        case(
            "n6_a_2_bar_silence_back_to_the_same_level_is_no_drop",
            30,
            &[with_gap(30, 16, 18), full(0, 16), full(18, 30)],
            &[],
        ),
        case(
            "n6b_a_3_bar_silence_back_to_the_same_level_is_no_drop",
            19,
            &[with_gap(19, 8, 11), full(0, 8), full(11, 19)],
            &[],
        ),
        case(
            "n7_a_loud_intro_then_a_quieter_section_is_no_drop",
            24,
            &[vec![(0, 24, Hats(0.2)), (12, 24, Pad(0.05))], full(0, 12)],
            &[],
        ),
        case(
            "n8_a_louder_hat_section_without_bass_is_no_drop",
            24,
            &[vec![(0, 12, Hats(0.1)), (12, 24, Hats(0.8)), (12, 24, Pad(0.3))]],
            &[],
        ),
    ]
}

/// The drops of `sound` in bars, with the `Structure` it carries.
fn found_bars(sound: &Sound) -> Result<Vec<f64>, Error> {
    Ok(sound.drops()?.iter().map(|drop| drop.t / BAR).collect())
}

#[test]
fn drops_are_found_where_bass_and_kick_enter_and_nowhere_else() -> Outcome {
    // measured: every drop lies within 0.002 bar of the bar where the bass enters
    for Case { id, sound, truth } in cases() {
        let found = found_bars(&sound)?;
        assert!(
            found.len() == truth.len() && found.iter().zip(&truth).all(|(f, &t)| (f - t as f64).abs() <= 0.05),
            "{id}: found at bars {found:?}, expected {truth:?}"
        );
    }
    Ok(())
}

#[test]
fn a_sound_without_a_tempo_has_no_drops_but_the_error() {
    let tone = Sound::from_samples(vec![sine(55.0, 0.4, RATE, 20 * RATE as usize)], RATE)
        .unwrap_or_else(|e| unreachable!("{e}"));
    assert!(matches!(tone.drops(), Err(Error::Invalid(text)) if text.contains("no tempo")));
}

#[test]
fn drops_are_sorted_inside_the_sound_scaled_and_written_by_a_bundle() -> Outcome {
    for Case { id, sound, .. } in cases() {
        let drops = sound.drops()?;
        assert!(drops.windows(2).all(|pair| pair[0].t < pair[1].t), "{id}: not sorted");
        assert!(
            drops
                .iter()
                .all(|d| (0.0..=sound.duration()).contains(&d.t) && (0.0..=1.0).contains(&d.strength)),
            "{id}: {drops:?}"
        );
        let bundle = Bundle {
            duration: Some(sound.duration()),
            events: BTreeMap::from([("drops".to_owned(), drops)]),
            ..Bundle::default()
        };
        bundle.to_json()?;
    }
    Ok(())
}

fn structure(drop_bars: u32, drop_share: f64, drop_min_span: f64) -> Structure {
    Structure::new(StructureParts {
        drop_bars,
        drop_share,
        drop_min_span,
        ..Default::default()
    })
    .unwrap_or_else(|e| unreachable!("{e}"))
}

#[test]
fn each_drop_parameter_changes_what_is_found() -> Outcome {
    let cases = cases();
    let by = |prefix: &str| {
        cases
            .iter()
            .find(|c| c.id.starts_with(prefix))
            .unwrap_or_else(|| unreachable!("{prefix}"))
    };
    // (case, structure, drops expected)
    let rows = [
        ("p1", structure(4, 0.8, 120.0), 0), // the span of the song is under the least a drop needs
        ("p1", structure(16, 0.8, 10.0), 0), // 8 quiet bars are fewer than 16
        ("n2b", structure(4, 0.6, 10.0), 1), // a 2-bar fade-in reaches 0.6 of the span at once
        ("n6b", structure(2, 0.8, 10.0), 1), // a 3-bar silence is a stretch without bass for 2 bars
        ("n9", structure(4, 0.51, 7.0), 0),  // the same step, 6 dB, is under the least span
        ("n9", structure(4, 0.51, 5.0), 1),  // a doubled faint bass is a step of its own above a least span of 5 dB
        ("n2b", structure(4, 0.8, 7.0), 1),  // a 2-bar fade-in makes 0.81 of its rise in its first bar
    ];
    for (prefix, structure, expected) in rows {
        let case = by(prefix);
        let found = case.sound.with_structure(structure).drops()?.len();
        assert_eq!(found, expected, "{}: {structure:?}", case.id);
    }
    Ok(())
}

#[test]
fn a_three_bar_stab_is_a_drop_only_when_three_bars_are_enough() -> Outcome {
    // a stab of bass and kick in bars 12 to 15 of a bass-less song
    let stab = arrangement(24, &[top(24), full(12, 15)].concat());
    assert_eq!(stab.with_structure(structure(4, 0.8, 10.0)).drops()?.len(), 0);
    assert_eq!(stab.with_structure(structure(3, 0.8, 10.0)).drops()?.len(), 1);
    Ok(())
}

#[test]
fn a_flat_low_end_has_no_drops_even_without_a_least_span() -> Outcome {
    // a click train at 120 beats per minute has a tempo and nothing in Sub and Bass: a span of zero is no drop
    let at: Vec<(f64, f64)> = (0..40).map(|k| (0.1 + f64::from(k) * 0.5, 0.5)).collect();
    let flat = Sound::from_samples(vec![clicks(&at, RATE, 20.0)], RATE)?.with_structure(structure(4, 0.8, 0.0));
    assert_eq!(flat.drops()?.len(), 0);
    Ok(())
}

#[test]
fn a_bigger_rise_is_a_stronger_drop() -> Outcome {
    // 40 bars, 31 of them without bass, 8 with a faint one and one bar of bass and kick, far above it after a bar
    // without: the strength is the rise of the levels as a share of the scale, so the bigger step is stronger
    let mut parts = top(40);
    parts.push((12, 20, Bass(0.02)));
    parts.extend(full(30, 31));
    let sound = arrangement(40, &parts).with_structure(structure(1, 0.8, 7.0));
    let drops = sound.drops()?;
    let strengths: Vec<(f64, f64)> = drops.iter().map(|d| (d.t / BAR, d.strength)).collect();
    assert_eq!(drops.len(), 2, "{strengths:?}");
    assert!((strengths[1].0 - 30.0).abs() < 0.1, "{strengths:?}");
    assert!(
        strengths[0].1 > 0.0 && strengths[0].1 < strengths[1].1 && strengths[1].1 <= 1.0,
        "{strengths:?}"
    );
    Ok(())
}

#[test]
fn a_structure_is_checked_once_at_construction() {
    let build = |bars, share, span| {
        Structure::new(StructureParts {
            drop_bars: bars,
            drop_share: share,
            drop_min_span: span,
            ..Default::default()
        })
    };
    let rows = [
        ("drop_bars", build(0, 0.8, 10.0)),
        ("drop_share", build(4, 0.49, 10.0)),
        ("drop_share", build(4, 0.5, 10.0)), // at half, a bar on the midpoint is both quiet and loud
        ("drop_share", build(4, 1.01, 10.0)),
        ("drop_share", build(4, f64::NAN, 10.0)),
        ("drop_min_span", build(4, 0.8, -0.1)),
        ("drop_min_span", build(4, 0.8, 120.5)),
    ];
    for (field, result) in rows {
        assert!(
            matches!(&result, Err(Error::Invalid(text)) if text.contains(field)),
            "{field}: {result:?}"
        );
    }
    assert!(build(1, 0.51, 0.0).is_ok());
    assert!(build(1000, 1.0, 120.0).is_ok());
}

#[test]
fn a_drop_is_found_whatever_beat_the_grid_calls_the_downbeat() -> Outcome {
    // the transition lies at beat 32 of the hats: 15 s, plus the beats put in front
    for (id, lead, accent) in [
        ("accent_on_beat_1", 0, true),
        ("accent_on_beat_2", 1, true),
        ("accent_on_beat_3", 2, true),
        ("accent_on_beat_4", 3, true),
        ("no_accent", 0, false),
        ("no_accent_shifted", 2, false),
    ] {
        let found = burst_song(lead, accent).drops()?;
        let truth = 32.0 * BEAT + lead as f64 * BEAT;
        assert!(
            found.len() == 1 && (found[0].t - truth).abs() <= BAR,
            "{id}: found {:?}, expected {truth}",
            found.iter().map(|d| d.t).collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[test]
fn a_slow_rise_is_one_drop_not_one_per_beat() -> Outcome {
    // a 4-bar fade-in at the lowest share: the beats around the step must not each count; one event, one drop
    let ramp = arrangement(
        24,
        &[
            top(24),
            vec![(0, 24, Kick), (8, 12, BassFadeIn(0.4)), (12, 24, Bass(0.4))],
        ]
        .concat(),
    )
    .with_structure(structure(4, 0.51, 10.0));
    assert_eq!(ramp.drops()?.len(), 1);
    Ok(())
}

/// Real masters, given as `BT_AUDIO_DROP_SONGS=path[@seconds],...` (a drop marked by hand, if any): prints the drops
/// found and the run time, and fails when a marked drop is not found within a beat or a drop is found before it.
/// Local only: the songs are third-party audio and never enter the repository.
#[test]
#[ignore = "needs real songs: set BT_AUDIO_DROP_SONGS"]
#[expect(
    clippy::print_stderr,
    reason = "the check exists to show what was found and how long it took"
)]
fn real_masters_have_their_marked_drop_and_no_earlier_one() -> Outcome {
    let Ok(songs) = std::env::var("BT_AUDIO_DROP_SONGS") else {
        return Ok(());
    };
    let mut wrong = Vec::new();
    for entry in songs.split(',') {
        let (path, mark) = entry
            .split_once('@')
            .map_or((entry, None), |(p, m)| (p, m.parse::<f64>().ok()));
        let sound = Sound::load(path)?;
        let started = std::time::Instant::now();
        let beat =
            sound.grid()?.beats.windows(2).map(|w| w[1] - w[0]).sum::<f64>() / (sound.grid()?.beats.len() - 1) as f64;
        let found: Vec<f64> = sound.drops()?.iter().map(|d| d.t).collect();
        eprintln!(
            "{path}: drops at {found:?}, beat {beat:.2} s, {:.1} s",
            started.elapsed().as_secs_f64()
        );
        if let Some(mark) = mark
            && (!found.iter().any(|t| (t - mark).abs() <= beat) || found.iter().any(|t| *t < mark - beat))
        {
            wrong.push(format!("{path}: marked {mark}, found {found:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
    Ok(())
}
