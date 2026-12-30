use crate::{candidate, features::RangeContext, scoring};
use pyo3::prelude::*;
use riichienv_core::{
    hand_evaluator::HandEvaluator,
    score,
    types::{Conditions, Meld, MeldType, Wind},
};

fn copies(wait: u8, ctx: &scoring::Context) -> u8 {
    4u8.saturating_sub(ctx.unavailable[usize::from(wait)])
}

fn qualifies(wait_count: u8, simple: u8, points: i32, extra_han: u32, turns: usize) -> bool {
    let good = wait_count >= 5;
    let valuable_early = (turns < 6 && good) || ((6..12).contains(&turns) && wait_count >= 10);
    (simple == 0 || wait_count >= 3)
        && (good || extra_han >= 1)
        && (points < 5200 || good)
        && (points < 7700 || valuable_early)
        && points < 12000
}

fn chase_qualifies(wait_count: u8, simple: u8, points: i32, riichi_points: i32) -> bool {
    (simple == 0 || wait_count >= 3)
        && points < 12000
        && (wait_count >= 5 || riichi_points >= 7700)
}

pub fn prior(
    tiles: &[u8],
    melds: &[Meld],
    legal: &[u8; 37],
    ctx: &scoring::Context,
    turns: usize,
) -> [u8; 37] {
    let mut result = [0; 37];
    let availability = RangeContext::new(ctx);
    let conditions = Conditions {
        player_wind: Wind::from(ctx.player_wind),
        round_wind: Wind::from(ctx.round_wind),
        ..Conditions::default()
    };
    for (cut, &allowed) in legal.iter().enumerate() {
        if allowed == 0 {
            continue;
        }
        let Some(index) = tiles.iter().position(|&tile| candidate::code(tile) == cut) else {
            continue;
        };
        let mut hand = tiles.to_vec();
        hand.remove(index);
        let evaluator = HandEvaluator::new(hand, melds.to_vec());
        let waits = evaluator.get_waits_u8();
        let mut wait_count = 0;
        let mut simple = 0;
        let mut points = i32::MAX;
        let mut extra_han = u32::MAX;
        let mut riichi_points = i32::MAX;
        for &wait in &waits {
            let left = copies(wait, ctx);
            if left == 0 {
                continue;
            }
            wait_count += left;
            if wait < 27 && (1..=7).contains(&(wait % 9)) {
                simple += left;
            }
            for (winning_tile, _) in availability.available_tiles(wait) {
                let dama = scoring::normalize_score(
                    evaluator.calc_with_indicators(
                        winning_tile, &ctx.dora, &[], Some(conditions.clone()),
                    ),
                    false,
                    false,
                );
                let dama_points = if dama.is_win {
                    score::calculate_score(dama.han as u8, dama.fu as u8, false, false, 0, 4)
                        .pay_ron as i32
                } else {
                    0
                };
                let declared = scoring::normalize_score(
                    evaluator.calc_with_indicators(
                        winning_tile,
                        &ctx.dora,
                        &[],
                        Some(Conditions { riichi: true, ..conditions.clone() }),
                    ),
                    false,
                    false,
                );
                let declared_points = if declared.is_win {
                    score::calculate_score(declared.han as u8, declared.fu as u8, false, false, 0, 4)
                        .pay_ron as i32
                } else {
                    0
                };
                points = points.min(dama_points);
                riichi_points = riichi_points.min(declared_points);
                extra_han = extra_han.min(declared.han.saturating_sub(1));
            }
        }
        if wait_count > 0 {
            let sensei = qualifies(wait_count, simple, points, extra_han, turns);
            let chasing = chase_qualifies(wait_count, simple, points, riichi_points);
            result[cut] = u8::from(sensei) | (u8::from(chasing) << 1);
        }
    }
    result
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn legacy_prior(
    py: Python<'_>,
    tiles: Vec<u8>,
    ankan: Vec<u8>,
    legal: [u8; 37],
    unavailable: [u8; 34],
    unavailable_red: [i32; 3],
    dora: Vec<u8>,
    winds: (u8, u8),
    turns: usize,
) -> [u8; 37] {
    let melds: Vec<_> = ankan
        .into_iter()
        .map(|base| {
            Meld::new(
                MeldType::Ankan,
                (4 * base..4 * base + 4).collect(),
                false,
                0,
                None,
            )
        })
        .collect();
    let ctx = scoring::Context {
        own_discards: vec![],
        missed_agari: false,
        unavailable,
        unavailable_red,
        dora,
        player_wind: winds.0,
        round_wind: winds.1,
    };
    py.detach(|| prior(&tiles, &melds, &legal, &ctx, turns))
}

#[cfg(test)]
mod tests {
    use super::{chase_qualifies, qualifies};

    #[test]
    fn chase_wait_and_value_thresholds() {
        assert!(chase_qualifies(5, 2, 0, 1000));
        assert!(chase_qualifies(3, 1, 5200, 7700));
        assert!(!chase_qualifies(3, 1, 5200, 7600));
        assert!(!chase_qualifies(2, 1, 5200, 7700));
        assert!(!chase_qualifies(5, 2, 12000, 12000));
    }

    #[test]
    fn live_wait_and_dama_thresholds() {
        assert!(!qualifies(4, 0, 0, 0, 0));
        assert!(qualifies(5, 0, 0, 0, 0));
        assert!(qualifies(5, 2, 0, 0, 0));
        assert!(!qualifies(2, 1, 0, 1, 0));
        assert!(qualifies(3, 1, 0, 1, 0));
        assert!(qualifies(5, 3, 0, 0, 0));
        assert!(qualifies(3, 3, 0, 1, 0));
        assert!(!qualifies(3, 3, 5200, 1, 0));
        assert!(qualifies(5, 3, 7700, 0, 5));
        assert!(!qualifies(5, 3, 7700, 0, 6));
        assert!(qualifies(10, 3, 7700, 0, 11));
        assert!(!qualifies(10, 3, 7700, 0, 12));
        assert!(!qualifies(10, 3, 12000, 0, 0));
    }
}
