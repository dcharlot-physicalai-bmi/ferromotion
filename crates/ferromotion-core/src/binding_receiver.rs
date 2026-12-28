//! Binding receiver for envelope v2 and `ferromorphic-chunk-binding 1`.
//!
//! A v3 chunk is authenticated by `chunk_sha256` before the binding is accepted.
//! `Late` is an ordering refusal and is checked before `Stale`. Plant time is an
//! exact rational. The stamp is one LF-terminated `ferromorphic-step 3` line per
//! substep. `predict_action_chunk` is not called here.

use crate::episode_v2::{
    BindingState, ChunkBinding, ChunkFacts, EpisodeEnvelopeV2, EpisodeError, NsRational,
    verify_chunk_binding,
};
use crate::smolvla_receiver::sha256;
use crate::smolvla_v3::{ActionChunkV3, V3Error, decode_action_chunk_v3};

/// Why the binding receiver refused a chunk, a binding, or a substep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiverError {
    ChunkHashMismatch,
    ChunkTruncated,
    ChunkMagic,
    ChunkVersion,
    ChunkBadT0,
    ChunkBadPeriod,
    GridIndexNotChunk,
    ChunkDecode,
    Binding(EpisodeError),
    Late,
    Stale,
    RepeatedT0,
    NoBinding,
    Overflow,
    ActionIndex,
    SubstepIndex,
    StampLine,
}

/// One stamped substep. `target` is the row applied, or the held row.
#[derive(Debug, Clone, PartialEq)]
pub struct Substep {
    pub line: String,
    pub target: Vec<f32>,
    pub hold: Hold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hold {
    None,
    Exhausted,
    Late,
    Stale,
}

impl Hold {
    fn token(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Exhausted => "exhausted",
            Self::Late => "late",
            Self::Stale => "stale",
        }
    }
}

struct Accepted {
    binding_sha256: [u8; 32],
    chunk_index: u64,
    t0: NsRational,
    n: u32,
    start_action: u32,
    rows: Vec<Vec<f32>>,
    last_action: u32,
}

/// Receiver for one envelope. A hold never crosses `episode_nonce`.
pub struct BindingReceiver {
    envelope: EpisodeEnvelopeV2,
    accepted: Option<Accepted>,
    previous: Option<BindingState>,
    last_refusal: Option<Hold>,
    last_target: Option<Vec<f32>>,
    stamp: Vec<u8>,
}

impl BindingReceiver {
    pub fn new(envelope: EpisodeEnvelopeV2) -> Self {
        Self {
            envelope,
            accepted: None,
            previous: None,
            last_refusal: None,
            last_target: None,
            stamp: Vec::new(),
        }
    }

    pub fn envelope(&self) -> &EpisodeEnvelopeV2 {
        &self.envelope
    }

    /// SHA-256 of the exact stamp lines written so far.
    pub fn stamp_stream_sha256(&self) -> [u8; 32] {
        sha256(&self.stamp)
    }

    pub fn stamp_bytes(&self) -> &[u8] {
        &self.stamp
    }

    /// Authenticate `chunk_bytes` against the binding, then accept or refuse.
    /// `plant` is the plant time at acceptance, as a reduced rational of nanoseconds.
    pub fn accept(
        &mut self,
        binding: &ChunkBinding,
        chunk_bytes: &[u8],
        plant: NsRational,
    ) -> Result<u32, ReceiverError> {
        let chunk = authenticate(binding, chunk_bytes, &self.envelope)?;
        // Late is ordering and is checked before Stale.
        if let Some(prev) = self.previous
            && rational_lt(binding.t0(), prev.t0())?
        {
            self.last_refusal = Some(Hold::Late);
            return Err(ReceiverError::Late);
        }
        let end = add_periods(
            binding.t0(),
            binding.n_action_steps(),
            self.envelope.period(),
        )?;
        if !plant_lt_end(plant, end)? {
            self.last_refusal = Some(Hold::Stale);
            return Err(ReceiverError::Stale);
        }
        let facts = ChunkFacts {
            t0: NsRational::try_new(chunk.t0_num_ns, chunk.t0_den)
                .map_err(|_| ReceiverError::ChunkBadT0)?,
            period: NsRational::try_new(chunk.period_num_ns, chunk.period_den)
                .map_err(|_| ReceiverError::ChunkBadPeriod)?,
            n_action_steps: chunk.n_action_steps,
        };
        let state = verify_chunk_binding(&self.envelope, binding, &facts, self.previous.as_ref())
            .map_err(|err| match err {
            EpisodeError::Late => ReceiverError::Late,
            EpisodeError::RepeatedT0 => ReceiverError::RepeatedT0,
            other => ReceiverError::Binding(other),
        })?;
        let start = if rational_lt(binding.t0(), plant)? && plant_lt_end(plant, end)? {
            action_index(plant, binding.t0(), self.envelope.period())?
        } else {
            0
        };
        let rows = rows_of(&chunk);
        self.accepted = Some(Accepted {
            binding_sha256: sha256(binding.to_text().as_bytes()),
            chunk_index: binding.chunk_index(),
            t0: binding.t0(),
            n: binding.n_action_steps(),
            start_action: start,
            rows,
            last_action: start,
        });
        self.previous = Some(state);
        self.last_refusal = None;
        Ok(start)
    }

    /// Stamp one substep at plant time `plant`. `nonce` must be this episode's nonce.
    pub fn substep(
        &mut self,
        plant: NsRational,
        nonce: [u8; 32],
    ) -> Result<Substep, ReceiverError> {
        if nonce != self.envelope.episode_nonce() {
            // A hold never crosses episode_nonce. The new nonce has no accepted binding.
            return Err(ReceiverError::NoBinding);
        }
        let period = self.envelope.period();
        let dt = self.envelope.dt();
        let steps =
            crate::episode_v2::steps_per_action(period, dt).map_err(|_| ReceiverError::Overflow)?;
        if steps == 0 || steps > u64::from(u32::MAX) {
            return Err(ReceiverError::Overflow);
        }
        let s = steps as u32;
        if let Some(accepted) = self.accepted.as_ref() {
            let end = add_periods(accepted.t0, accepted.n, period)?;
            if !rational_lt(plant, accepted.t0)? && plant_lt_end(plant, end)? {
                let action = action_index(plant, accepted.t0, period)?;
                if action >= accepted.start_action && action < accepted.n {
                    let sub = substep_index(plant, accepted.t0, period, dt)?;
                    if sub >= s {
                        return Err(ReceiverError::Overflow);
                    }
                    let target = accepted.rows[action as usize].clone();
                    let line = stamp_line(
                        &accepted.binding_sha256,
                        accepted.chunk_index,
                        action,
                        sub,
                        Hold::None,
                    );
                    self.stamp.extend_from_slice(line.as_bytes());
                    self.last_target = Some(target.clone());
                    if let Some(accepted) = self.accepted.as_mut() {
                        accepted.last_action = action;
                    }
                    return Ok(Substep {
                        line,
                        target,
                        hold: Hold::None,
                    });
                }
            }
        }
        let Some(accepted) = self.accepted.as_ref() else {
            return Err(ReceiverError::NoBinding);
        };
        let Some(target) = self.last_target.clone() else {
            return Err(ReceiverError::NoBinding);
        };
        let hold = self.last_refusal.unwrap_or(Hold::Exhausted);
        let sub = substep_index_unbounded(plant, self.envelope.origin_ns(), dt)?;
        let sub = sub % s;
        let line = stamp_line(
            &accepted.binding_sha256,
            accepted.chunk_index,
            accepted.last_action,
            sub,
            hold,
        );
        self.stamp.extend_from_slice(line.as_bytes());
        Ok(Substep { line, target, hold })
    }
}

fn authenticate(
    binding: &ChunkBinding,
    chunk_bytes: &[u8],
    envelope: &EpisodeEnvelopeV2,
) -> Result<ActionChunkV3, ReceiverError> {
    const MAGIC: &[u8] = b"FERRIC-SMOLVLA-CHUNK\0";
    if chunk_bytes.len() < MAGIC.len() {
        if MAGIC.starts_with(chunk_bytes) {
            return Err(ReceiverError::ChunkTruncated);
        }
        return Err(ReceiverError::ChunkMagic);
    }
    if &chunk_bytes[..MAGIC.len()] != MAGIC {
        return Err(ReceiverError::ChunkMagic);
    }
    let (chunk, digest) = decode_action_chunk_v3(chunk_bytes).map_err(map_decode)?;
    if digest != binding.chunk_sha256() {
        return Err(ReceiverError::ChunkHashMismatch);
    }
    let t0 = NsRational::try_new(chunk.t0_num_ns, chunk.t0_den)
        .map_err(|_| ReceiverError::ChunkBadT0)?;
    let period = NsRational::try_new(chunk.period_num_ns, chunk.period_den)
        .map_err(|_| ReceiverError::ChunkBadPeriod)?;
    if period != binding.period() || period != envelope.period() {
        return Err(ReceiverError::ChunkBadPeriod);
    }
    if t0 != binding.t0() {
        let chunk_k = grid_k(envelope.origin_ns(), envelope.period(), t0)?;
        let binding_k = grid_k(envelope.origin_ns(), envelope.period(), binding.t0())?;
        if chunk_k != binding_k {
            return Err(ReceiverError::GridIndexNotChunk);
        }
        return Err(ReceiverError::ChunkBadT0);
    }
    Ok(chunk)
}

fn map_decode(err: V3Error) -> ReceiverError {
    match err {
        V3Error::BadMagic => ReceiverError::ChunkMagic,
        V3Error::BadVersion => ReceiverError::ChunkVersion,
        V3Error::Truncated => ReceiverError::ChunkTruncated,
        V3Error::ZeroDenominator | V3Error::Unreduced => ReceiverError::ChunkBadT0,
        V3Error::Period => ReceiverError::ChunkBadPeriod,
        _ => ReceiverError::ChunkDecode,
    }
}

fn rows_of(chunk: &ActionChunkV3) -> Vec<Vec<f32>> {
    let dim = chunk.action_dim as usize;
    chunk.values.chunks(dim).map(|row| row.to_vec()).collect()
}

fn stamp_line(
    binding_sha256: &[u8; 32],
    chunk_index: u64,
    action_index: u32,
    substep_index: u32,
    hold: Hold,
) -> String {
    let hex: String = binding_sha256.iter().map(|b| format!("{b:02x}")).collect();
    format!(
        "stamp {hex} {chunk_index} {action_index} {substep_index} {}\n",
        hold.token()
    )
}

/// Check one canonical stamp line against `n_action_steps` and `S`.
pub fn check_stamp_line(line: &str, n_action_steps: u32, steps: u32) -> Result<(), ReceiverError> {
    let line = line.strip_suffix('\n').unwrap_or(line);
    let parts: Vec<&str> = line.split(' ').collect();
    if parts.len() != 6 || parts[0] != "stamp" {
        return Err(ReceiverError::StampLine);
    }
    if parts[1].len() != 64
        || !parts[1]
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        return Err(ReceiverError::StampLine);
    }
    let action: u32 = parts[3].parse().map_err(|_| ReceiverError::StampLine)?;
    let sub: u32 = parts[4].parse().map_err(|_| ReceiverError::StampLine)?;
    if action >= n_action_steps {
        return Err(ReceiverError::ActionIndex);
    }
    if sub >= steps {
        return Err(ReceiverError::SubstepIndex);
    }
    if !matches!(parts[5], "none" | "exhausted" | "late" | "stale") {
        return Err(ReceiverError::StampLine);
    }
    Ok(())
}

fn grid_k(origin_ns: u64, period: NsRational, t0: NsRational) -> Result<u64, ReceiverError> {
    let lhs = mul(u128::from(t0.num_ns()), u128::from(period.den()))?;
    let base = mul(
        mul(u128::from(origin_ns), u128::from(period.den()))?,
        u128::from(t0.den()),
    )?;
    if lhs < base {
        return Err(ReceiverError::ChunkBadT0);
    }
    let step = mul(u128::from(period.num_ns()), u128::from(t0.den()))?;
    if step == 0 || (lhs - base) % step != 0 {
        return Err(ReceiverError::ChunkBadT0);
    }
    let k = (lhs - base) / step;
    u64::try_from(k).map_err(|_| ReceiverError::Overflow)
}

#[derive(Clone, Copy)]
struct Wide {
    num: u128,
    den: u128,
}

fn wide(value: NsRational) -> Wide {
    Wide {
        num: u128::from(value.num_ns()),
        den: u128::from(value.den()),
    }
}

fn add_periods(t0: NsRational, n: u32, period: NsRational) -> Result<Wide, ReceiverError> {
    let left = mul(u128::from(t0.num_ns()), u128::from(period.den()))?;
    let right = mul(
        mul(u128::from(n), u128::from(period.num_ns()))?,
        u128::from(t0.den()),
    )?;
    let num = left.checked_add(right).ok_or(ReceiverError::Overflow)?;
    let den = mul(u128::from(t0.den()), u128::from(period.den()))?;
    Ok(Wide { num, den })
}

fn rational_lt(left: NsRational, right: NsRational) -> Result<bool, ReceiverError> {
    wide_lt(wide(left), wide(right))
}

fn wide_lt(left: Wide, right: Wide) -> Result<bool, ReceiverError> {
    Ok(mul(left.num, right.den)? < mul(right.num, left.den)?)
}

fn plant_lt_end(plant: NsRational, end: Wide) -> Result<bool, ReceiverError> {
    wide_lt(wide(plant), end)
}

fn action_index(
    plant: NsRational,
    t0: NsRational,
    period: NsRational,
) -> Result<u32, ReceiverError> {
    let delta = sub(wide(plant), wide(t0))?;
    let index = floor_div(delta, wide(period))?;
    u32::try_from(index).map_err(|_| ReceiverError::Overflow)
}

fn substep_index(
    plant: NsRational,
    t0: NsRational,
    period: NsRational,
    dt: NsRational,
) -> Result<u32, ReceiverError> {
    let action = action_index(plant, t0, period)?;
    let start = add_periods(t0, action, period)?;
    let offset = sub(wide(plant), start)?;
    let index = floor_div(offset, wide(dt))?;
    u32::try_from(index).map_err(|_| ReceiverError::Overflow)
}

fn substep_index_unbounded(
    plant: NsRational,
    origin_ns: u64,
    dt: NsRational,
) -> Result<u32, ReceiverError> {
    let origin = Wide {
        num: u128::from(origin_ns),
        den: 1,
    };
    let offset = sub(wide(plant), origin)?;
    let index = floor_div(offset, wide(dt))?;
    u32::try_from(index).map_err(|_| ReceiverError::Overflow)
}

fn sub(left: Wide, right: Wide) -> Result<Wide, ReceiverError> {
    let l = mul(left.num, right.den)?;
    let r = mul(right.num, left.den)?;
    if l < r {
        return Err(ReceiverError::Overflow);
    }
    let den = mul(left.den, right.den)?;
    Ok(Wide { num: l - r, den })
}

fn floor_div(left: Wide, right: Wide) -> Result<u128, ReceiverError> {
    let num = mul(left.num, right.den)?;
    let den = mul(left.den, right.num)?;
    if den == 0 {
        return Err(ReceiverError::Overflow);
    }
    Ok(num / den)
}

fn mul(a: u128, b: u128) -> Result<u128, ReceiverError> {
    a.checked_mul(b).ok_or(ReceiverError::Overflow)
}
