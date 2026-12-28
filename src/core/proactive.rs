use crate::core::config::ProactiveReplyConfig;
use std::collections::hash_map::RandomState;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::watch;

const MAX_TRACKED_MSG_SEQS: usize = 512;
const MAX_TRACKED_RECALLS: usize = 128;

/// Compute the per-message trigger probability for message `count_since_reset` (1-based)
/// given target expected frequency `frequency` (default 200).
///
/// Properties:
/// - Strictly `0.0` for `count_since_reset <= floor(0.25 * frequency)` (quiet cooldown zone).
/// - Uses a shifted discrete Rayleigh hazard (`S(x) = exp(-(x / lambda)^2)` for
///   `x = count_since_reset - threshold >= 1`) calibrated so the exact discrete expectation is
///   `E[K] == frequency`, with ~95.8% of triggers falling naturally inside `[25%, 175%]`.
/// - Has NO upper cap at 175% and NO forced/guaranteed trigger (`p` is always strictly `< 1.0`).
pub fn proactive_trigger_probability(count_since_reset: u32, frequency: u32) -> f64 {
    let freq = frequency.max(2);
    let threshold = ((freq as f64) * 0.25).floor() as u32;
    if count_since_reset <= threshold {
        return 0.0;
    }
    let x = (count_since_reset - threshold) as f64;
    let tail_mean = ((freq as f64) - (threshold as f64)).max(1.0);
    // Discrete continuity correction: sum_{k=0}^inf exp(-(k/lambda)^2) ≈ 0.5 + lambda*sqrt(pi)/2.
    let lambda = ((tail_mean - 0.5).max(0.5)) * 2.0 / std::f64::consts::PI.sqrt();
    let exponent = -((2.0 * x - 1.0) / (lambda * lambda));
    let hazard = 1.0 - exponent.exp();
    // Never allow float rounding to turn an extreme tail into a 100% forced reply.
    hazard.clamp(0.0, 0.999_999)
}

/// Generate a uniform random f64 in `[0.0, 1.0)` using OS-seeded `RandomState` + SplitMix64 mixing,
/// avoiding external RNG dependencies.
pub fn next_unit_f64() -> f64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let state = RandomState::new();
    let mut hasher = state.build_hasher();
    hasher.write_u64(seq);
    let mut z = hasher.finish().wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    // Top 53 bits -> exact IEEE-754 f64 in [0, 1).
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProactiveAbortReason {
    TargetRecalled,
    UnknownTarget { target_msg_id: i64 },
    Stale { elapsed: u64, max_staleness: u32 },
}

#[derive(Debug)]
struct InFlightProactive {
    run_id: u64,
    anchor_seq: u64,
    max_staleness: u32,
    locked_target_msg_id: Option<i64>,
    cancel_tx: watch::Sender<bool>,
}

#[derive(Debug, Default)]
struct GroupProactiveState {
    seq: u64,
    msgs_since_reset: u32,
    msg_seqs: VecDeque<(i64, u64)>,
    recalled_ids: VecDeque<i64>,
    in_flight: Option<InFlightProactive>,
}

impl GroupProactiveState {
    fn find_msg_seq(&self, message_id: i64) -> Option<u64> {
        self.msg_seqs
            .iter()
            .rev()
            .find_map(|&(mid, seq)| (mid == message_id).then_some(seq))
    }

    fn is_recalled(&self, message_id: i64) -> bool {
        self.recalled_ids.iter().any(|&mid| mid == message_id)
    }
}

pub struct ProactiveInFlightGuard {
    tracker: Arc<ProactiveReplyTracker>,
    group_id: i64,
    run_id: u64,
}

impl Drop for ProactiveInFlightGuard {
    fn drop(&mut self) {
        self.tracker.finish_in_flight(self.group_id, self.run_id);
    }
}

pub struct ProactiveTriggerTicket {
    pub run_id: u64,
    pub trigger_seq: u64,
    pub count_at_trigger: u32,
    pub probability: f64,
    pub cancel_rx: watch::Receiver<bool>,
    pub guard: ProactiveInFlightGuard,
}

#[derive(Debug, Default)]
pub struct ProactiveReplyTracker {
    next_run_id: AtomicU64,
    groups: Mutex<HashMap<i64, GroupProactiveState>>,
}

impl ProactiveReplyTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record an incoming non-bot, non-ignored group message, advance the group's sequence
    /// counter, and immediately cancel any in-flight proactive reply whose anchor has now
    /// exceeded `max_staleness`.
    pub fn observe_message(&self, group_id: i64, message_id: i64) -> u64 {
        let mut groups = self.groups.lock().unwrap_or_else(|e| e.into_inner());
        let state = groups.entry(group_id).or_default();
        if let Some(existing_seq) = state.find_msg_seq(message_id) {
            return existing_seq;
        }
        state.seq = state.seq.saturating_add(1);
        let seq = state.seq;
        state.msg_seqs.push_back((message_id, seq));
        while state.msg_seqs.len() > MAX_TRACKED_MSG_SEQS {
            state.msg_seqs.pop_front();
        }
        if let Some(flight) = &state.in_flight {
            let advanced = seq.saturating_sub(flight.anchor_seq);
            if advanced > u64::from(flight.max_staleness) {
                let _ = flight.cancel_tx.send(true);
                eprintln!(
                    "[proactive] cancelled in-flight turn in group={group_id} (run_id={}, advanced={advanced} > max_staleness={})",
                    flight.run_id, flight.max_staleness
                );
            }
        }
        seq
    }

    /// Record a group message recall; if an in-flight proactive turn already locked onto
    /// that target message, cancel it immediately.
    pub fn record_recall(&self, group_id: i64, message_id: i64) {
        let mut groups = self.groups.lock().unwrap_or_else(|e| e.into_inner());
        let state = groups.entry(group_id).or_default();
        if !state.is_recalled(message_id) {
            state.recalled_ids.push_back(message_id);
            while state.recalled_ids.len() > MAX_TRACKED_RECALLS {
                state.recalled_ids.pop_front();
            }
        }
        if let Some(flight) = &state.in_flight {
            if flight.locked_target_msg_id == Some(message_id) {
                let _ = flight.cancel_tx.send(true);
                eprintln!(
                    "[proactive] cancelled in-flight turn in group={group_id} (run_id={}): target #{message_id} was recalled",
                    flight.run_id
                );
            }
        }
    }

    /// Cancel any currently running proactive banter turn in `group_id` (e.g., when someone
    /// directly @mentions or sends a command to the bot in that group).
    pub fn cancel_in_flight(&self, group_id: i64, reason: &str) -> bool {
        let groups = self.groups.lock().unwrap_or_else(|e| e.into_inner());
        let Some(flight) = groups.get(&group_id).and_then(|s| s.in_flight.as_ref()) else {
            return false;
        };
        let _ = flight.cancel_tx.send(true);
        eprintln!(
            "[proactive] cancelled in-flight turn in group={group_id} (run_id={}): {reason}",
            flight.run_id
        );
        true
    }

    pub fn message_seq(&self, group_id: i64, message_id: i64) -> Option<u64> {
        let groups = self.groups.lock().unwrap_or_else(|e| e.into_inner());
        groups.get(&group_id)?.find_msg_seq(message_id)
    }

    /// Advance the proactive counter for `group_id` and roll against the configured frequency.
    /// Returns a `ProactiveTriggerTicket` if matched and no proactive turn is currently in flight.
    pub fn try_trigger(
        self: &Arc<Self>,
        group_id: i64,
        cfg: &ProactiveReplyConfig,
    ) -> Option<ProactiveTriggerTicket> {
        self.try_trigger_with_roll(group_id, cfg, next_unit_f64)
    }

    pub fn try_trigger_with_roll<F>(
        self: &Arc<Self>,
        group_id: i64,
        cfg: &ProactiveReplyConfig,
        roll_fn: F,
    ) -> Option<ProactiveTriggerTicket>
    where
        F: FnOnce() -> f64,
    {
        if !cfg.enabled {
            return None;
        }
        let mut groups = self.groups.lock().unwrap_or_else(|e| e.into_inner());
        let state = groups.entry(group_id).or_default();
        if state.in_flight.is_some() {
            return None;
        }
        state.msgs_since_reset = state.msgs_since_reset.saturating_add(1);
        let count = state.msgs_since_reset;
        let prob = proactive_trigger_probability(count, cfg.frequency);
        if prob <= 0.0 {
            return None;
        }
        let roll = roll_fn();
        if roll >= prob {
            return None;
        }

        // Matched! Reset counter and arm in-flight staleness monitor anchored at current seq.
        state.msgs_since_reset = 0;
        let run_id = self.next_run_id.fetch_add(1, Ordering::Relaxed) + 1;
        let trigger_seq = state.seq;
        let (cancel_tx, cancel_rx) = watch::channel(false);
        state.in_flight = Some(InFlightProactive {
            run_id,
            anchor_seq: trigger_seq,
            max_staleness: cfg.max_staleness,
            locked_target_msg_id: None,
            cancel_tx,
        });
        Some(ProactiveTriggerTicket {
            run_id,
            trigger_seq,
            count_at_trigger: count,
            probability: prob,
            cancel_rx,
            guard: ProactiveInFlightGuard {
                tracker: Arc::clone(self),
                group_id,
                run_id,
            },
        })
    }

    /// Validate that the model's chosen reply target is neither recalled nor past `max_staleness`
    /// subsequent group messages, and lock the in-flight staleness anchor to that target message
    /// so any burst arriving during multi-bubble delivery will cancel remaining bubbles.
    pub fn lock_and_check_target(
        &self,
        group_id: i64,
        run_id: u64,
        target_msg_id: Option<i64>,
        fallback_trigger_seq: u64,
        max_staleness: u32,
    ) -> Result<u64, ProactiveAbortReason> {
        let mut groups = self.groups.lock().unwrap_or_else(|e| e.into_inner());
        let state = groups.entry(group_id).or_default();

        if let Some(mid) = target_msg_id {
            if state.is_recalled(mid) {
                return Err(ProactiveAbortReason::TargetRecalled);
            }
        }
        let target_seq = match target_msg_id {
            Some(mid) => state
                .find_msg_seq(mid)
                .ok_or(ProactiveAbortReason::UnknownTarget { target_msg_id: mid })?,
            None => fallback_trigger_seq,
        };
        let elapsed = state.seq.saturating_sub(target_seq);
        if elapsed > u64::from(max_staleness) {
            return Err(ProactiveAbortReason::Stale {
                elapsed,
                max_staleness,
            });
        }
        if let Some(flight) = state.in_flight.as_mut() {
            if flight.run_id == run_id {
                flight.anchor_seq = target_seq;
                flight.locked_target_msg_id = target_msg_id;
            }
        }
        Ok(elapsed)
    }

    fn finish_in_flight(&self, group_id: i64, run_id: u64) {
        let mut groups = self.groups.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(state) = groups.get_mut(&group_id) {
            if state.in_flight.as_ref().is_some_and(|f| f.run_id == run_id) {
                state.in_flight = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg(frequency: u32, max_staleness: u32) -> ProactiveReplyConfig {
        ProactiveReplyConfig {
            enabled: true,
            frequency,
            max_staleness,
            context_messages: 50,
            model: None,
        }
    }

    #[test]
    fn probability_is_zero_below_25_percent_and_never_forced() {
        for k in 0..=50 {
            assert_eq!(proactive_trigger_probability(k, 200), 0.0);
        }
        assert!(proactive_trigger_probability(51, 200) > 0.0);
        // Even way beyond 175% (350), probability stays strictly < 1.0 (no forced cap).
        for k in [350, 500, 1000, 5000] {
            let p = proactive_trigger_probability(k, 200);
            assert!(p > 0.0 && p < 1.0, "expected 0 < p < 1 at k={k}, got {p}");
        }
    }

    #[test]
    fn discrete_expectation_matches_frequency_and_band_without_175_cap() {
        for freq in [20u32, 50, 100, 200, 500] {
            let mut survival = 1.0_f64;
            let mut expected = 0.0_f64;
            let mut prob_in_band = 0.0_f64;
            let mut prob_above_175 = 0.0_f64;
            let upper_band = ((freq as f64) * 1.75).round() as u32;
            let lower_band = ((freq as f64) * 0.25).floor() as u32;

            for k in 1..=(freq * 10) {
                let h = proactive_trigger_probability(k, freq);
                let pmf = survival * h;
                expected += (k as f64) * pmf;
                if k > lower_band && k <= upper_band {
                    prob_in_band += pmf;
                } else if k > upper_band {
                    prob_above_175 += pmf;
                }
                survival *= 1.0 - h;
            }
            assert!(
                (expected - freq as f64).abs() < 0.15,
                "freq={freq}: expected {expected} too far from {freq}"
            );
            assert!(
                prob_in_band > 0.90 && prob_in_band < 0.98,
                "freq={freq}: prob_in_band={prob_in_band}"
            );
            assert!(
                prob_above_175 > 0.02,
                "freq={freq}: expected non-zero open tail past 175%, got {prob_above_175}"
            );
        }
    }

    #[test]
    fn tracker_cancels_in_flight_on_staleness_and_checks_target_freshness() {
        let tracker = Arc::new(ProactiveReplyTracker::new());
        let cfg = test_cfg(20, 5); // threshold = 5, max_staleness = 5
        let gid = 100001;

        // First 5 messages: never triggers (cooldown zone).
        for mid in 1..=5 {
            tracker.observe_message(gid, mid);
            assert!(tracker.try_trigger_with_roll(gid, &cfg, || 0.0).is_none());
        }

        // Message 6: past 25%, roll=0.0 triggers!
        let seq6 = tracker.observe_message(gid, 6);
        let ticket = tracker
            .try_trigger_with_roll(gid, &cfg, || 0.0)
            .expect("should trigger after 25% threshold");
        assert_eq!(ticket.trigger_seq, seq6);
        assert_eq!(ticket.count_at_trigger, 6);
        assert!(!*ticket.cancel_rx.borrow());

        // While in-flight, another trigger is blocked.
        tracker.observe_message(gid, 7);
        assert!(tracker.try_trigger_with_roll(gid, &cfg, || 0.0).is_none());

        // Choosing target #1 (seq=1) when current_seq=7 -> elapsed=6 > 5 -> Stale!
        assert_eq!(
            tracker.lock_and_check_target(gid, ticket.run_id, Some(1), ticket.trigger_seq, 5),
            Err(ProactiveAbortReason::Stale {
                elapsed: 6,
                max_staleness: 5,
            })
        );

        // Choosing target #4 (seq=4) when current_seq=7 -> elapsed=3 <= 5 -> OK!
        // Also locks anchor_seq to 4 and locked_target_msg_id to 4.
        assert_eq!(
            tracker.lock_and_check_target(gid, ticket.run_id, Some(4), ticket.trigger_seq, 5),
            Ok(3)
        );
        assert!(!*ticket.cancel_rx.borrow());

        // Two more messages (seq=8, 9): elapsed from anchor 4 is 5 (still <= 5).
        tracker.observe_message(gid, 8);
        tracker.observe_message(gid, 9);
        assert!(!*ticket.cancel_rx.borrow());

        // One more message (seq=10): elapsed from anchor 4 is 6 > 5 -> cancels immediately!
        tracker.observe_message(gid, 10);
        assert!(*ticket.cancel_rx.borrow());

        drop(ticket);
    }

    #[test]
    fn tracker_aborts_when_target_is_recalled_or_unknown_or_direct_at_arrives() {
        let tracker = Arc::new(ProactiveReplyTracker::new());
        let cfg = test_cfg(8, 10); // threshold = 2
        let gid = 100002;

        for mid in 1..=3 {
            tracker.observe_message(gid, mid);
            if mid < 3 {
                assert!(tracker.try_trigger_with_roll(gid, &cfg, || 0.0).is_none());
            }
        }
        let ticket = tracker
            .try_trigger_with_roll(gid, &cfg, || 0.0)
            .expect("trigger on msg 3");

        // Unknown message ID is rejected.
        assert_eq!(
            tracker.lock_and_check_target(gid, ticket.run_id, Some(9999), ticket.trigger_seq, 10),
            Err(ProactiveAbortReason::UnknownTarget {
                target_msg_id: 9999
            })
        );

        // Recalled target is rejected.
        tracker.record_recall(gid, 2);
        assert_eq!(
            tracker.lock_and_check_target(gid, ticket.run_id, Some(2), ticket.trigger_seq, 10),
            Err(ProactiveAbortReason::TargetRecalled)
        );

        // Locking valid target #3 then recalling #3 cancels in-flight immediately.
        assert_eq!(
            tracker.lock_and_check_target(gid, ticket.run_id, Some(3), ticket.trigger_seq, 10),
            Ok(0)
        );
        tracker.record_recall(gid, 3);
        assert!(*ticket.cancel_rx.borrow());

        drop(ticket);

        // Direct @ cancellation works cleanly.
        for mid in 4..=6 {
            tracker.observe_message(gid, mid);
            if mid < 6 {
                assert!(tracker.try_trigger_with_roll(gid, &cfg, || 0.0).is_none());
            }
        }
        let ticket2 = tracker
            .try_trigger_with_roll(gid, &cfg, || 0.0)
            .expect("second trigger after reset");
        assert!(tracker.cancel_in_flight(gid, "direct mention"));
        assert!(*ticket2.cancel_rx.borrow());
    }
}
