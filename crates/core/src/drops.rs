//! Drops: where bass and kick enter after a stretch without them.

use crate::formats::Event;
use crate::sections::levels_between;
use crate::{Error, Sound};

/// The value `q` of the way up the sorted values, by nearest rank.
fn quantile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )] // a window is a few dozen beats
    let rank = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[rank]
}

fn mean(values: &[f64]) -> f64 {
    #[allow(clippy::cast_precision_loss)] // a window is a few dozen beats
    let count = values.len() as f64;
    values.iter().sum::<f64>() / count
}

/// Read at beat resolution, not bar: the downbeat of a grid is a guess where nothing accents it (four on the floor),
/// and a bar shifted off the true bar line blends the quiet and loud sides of a drop. The beats are right whatever
/// the downbeat.
///
/// A drop is judged by its own neighbourhood, not the song, in Sub and in Bass each: `drop_share` of the `n` beats
/// before a beat lie under a level and `drop_share` of the `n` after it over one at least `drop_min_span` higher
/// (a stab shorter than `n` beats has too few), and the bar either side of the beat makes `drop_share` of the rise
/// between the medians (a step, not a ramp). Shares of beats carry a master that pumps on every beat; a song-wide
/// percentile span and every-beat tests did not. Either band can step: a kick that never leaves leaves Sub flat
/// while the bass line returns.
pub(crate) fn drops(sound: &Sound) -> Result<Vec<Event>, Error> {
    let structure = sound.structure();
    let grid = sound.grid()?;
    let levels = levels_between(sound, &grid.beats)?;
    let bar = grid.meter.get();
    let n = structure.drop_bars() as usize * bar;
    let share = structure.drop_share();
    let least = structure.drop_min_span() / sound.analysis().floor().abs();
    // (beat, rise) of each beat that has a step in Sub or in Bass
    let mut steps: Vec<(usize, f64)> = Vec::new();
    for band in [0, 1] {
        let level: Vec<f64> = levels.iter().map(|beat| beat[band]).collect();
        steps.extend((n..=level.len().saturating_sub(n)).filter_map(|i| {
            let (before, after) = (&level[i - n..i], &level[i..i + n]);
            let rise = quantile(after, 1.0 - share) - quantile(before, share);
            let whole = quantile(after, 0.5) - quantile(before, 0.5);
            let near = mean(&level[i..i + bar]) - mean(&level[i - bar..i]);
            (rise > 0.0 && rise >= least && near >= share * whole).then_some((i, rise))
        }));
    }
    // one drop is one event: the steepest beat, then none within `n` beats of it
    steps.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut drops: Vec<(usize, f64)> = Vec::new();
    for step in steps {
        if drops.iter().all(|d| d.0.abs_diff(step.0) >= n) {
            drops.push(step);
        }
    }
    drops.sort_by_key(|d| d.0);
    Ok(drops
        .into_iter()
        .map(|(i, rise)| Event {
            t: grid.beats[i],
            // the rise on the energy scale, which spans the floor's decibels: a fixed rule, at most 1 by construction
            strength: rise,
            duration: None,
            label: None,
            pitch: None,
        })
        .collect())
}
