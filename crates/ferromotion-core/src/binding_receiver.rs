//! Binding receiver for envelope v2 and `ferromorphic-chunk-binding 1`.
//!
//! A v3 chunk is authenticated by `chunk_sha256` before the binding is accepted.
//! `Late` is an ordering refusal and is checked before `Stale`. Plant time is an
//! exact rational. The stamp is a `ferromorphic-step 3` stream: the header line,
//! then one LF-terminated line per substep. `predict_action_chunk` is not called here.

/// Header line of a `ferromorphic-step 3` stamp stream, without its newline.
pub const STEP_STAMP_HEADER: &str = "ferromorphic-step 3";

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
    accepted_at: u64,
}

/// A binding accepted in this episode, and the plant substep at which it was accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcceptedBinding {
    binding: ChunkBinding,
    sha256: [u8; 32],
    accepted_at: u64,
}

impl AcceptedBinding {
    /// The binding record.
    #[must_use]
    pub fn binding(&self) -> &ChunkBinding {
        &self.binding
    }

    /// SHA-256 of its exact canonical text.
    #[must_use]
    pub fn sha256(&self) -> [u8; 32] {
        self.sha256
    }

    /// The plant substep at which it was accepted.
    #[must_use]
    pub fn accepted_at(&self) -> u64 {
        self.accepted_at
    }
}

/// Receiver for one envelope. A hold never crosses `episode_nonce`.
///
/// Only the newest accepted binding is applied. When that binding ends, the
/// receiver holds. It does not fall back to an older binding that still covers
/// the plant time, because that fallback would drop `chunk_index`.
pub struct BindingReceiver {
    envelope: EpisodeEnvelopeV2,
    mode: &'static str,
    accepted: Option<Accepted>,
    history: Vec<AcceptedBinding>,
    previous: Option<BindingState>,
    last_refusal: Option<Hold>,
    last_target: Option<Vec<f32>>,
    stamp: Vec<u8>,
}

impl BindingReceiver {
    pub fn new(envelope: EpisodeEnvelopeV2) -> Self {
        Self {
            envelope,
            mode: "clocked",
            accepted: None,
            history: Vec::new(),
            previous: None,
            last_refusal: None,
            last_target: None,
            stamp: Vec::new(),
        }
    }

    /// Bindings accepted so far, in acceptance order.
    #[must_use]
    pub fn accepted_bindings(&self) -> &[AcceptedBinding] {
        &self.history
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
        let accepted_at = step_of(&self.envelope, plant)?;
        let binding_sha256 = sha256(binding.to_text().as_bytes());
        self.accepted = Some(Accepted {
            binding_sha256,
            chunk_index: binding.chunk_index(),
            t0: binding.t0(),
            n: binding.n_action_steps(),
            start_action: start,
            rows,
            last_action: start,
            accepted_at,
        });
        self.history.push(AcceptedBinding {
            binding: *binding,
            sha256: binding_sha256,
            accepted_at,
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
        let step = step_of(&self.envelope, plant)?;
        let sub = u32::try_from(step % u64::from(s)).map_err(|_| ReceiverError::Overflow)?;
        if let Some(accepted) = self.accepted.as_ref() {
            let end = add_periods(accepted.t0, accepted.n, period)?;
            if accepted.accepted_at <= step
                && !rational_lt(plant, accepted.t0)?
                && plant_lt_end(plant, end)?
            {
                let action = action_index(plant, accepted.t0, period)?;
                if action >= accepted.start_action && action < accepted.n {
                    let target = accepted.rows[action as usize].clone();
                    let line = stamp_line(
                        self.envelope.epoch(),
                        step,
                        self.envelope.dt_bits(),
                        self.mode,
                        &accepted.binding_sha256,
                        accepted.chunk_index,
                        action,
                        sub,
                        Hold::None,
                    );
                    self.push_stamp(&line);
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
        let line = stamp_line(
            self.envelope.epoch(),
            step,
            self.envelope.dt_bits(),
            self.mode,
            &accepted.binding_sha256,
            accepted.chunk_index,
            accepted.last_action,
            sub,
            hold,
        );
        self.push_stamp(&line);
        Ok(Substep { line, target, hold })
    }

    fn push_stamp(&mut self, line: &str) {
        if self.stamp.is_empty() {
            self.stamp.extend_from_slice(STEP_STAMP_HEADER.as_bytes());
            self.stamp.push(b'\n');
        }
        self.stamp.extend_from_slice(line.as_bytes());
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
    epoch: u64,
    step: u64,
    dt_bits: u64,
    mode: &str,
    binding_sha256: &[u8; 32],
    chunk_index: u64,
    action_index: u32,
    substep_index: u32,
    hold: Hold,
) -> String {
    let hex: String = binding_sha256.iter().map(|b| format!("{b:02x}")).collect();
    format!(
        "epoch {epoch} step {step} dt_bits {dt_bits:016x} mode {mode} binding_sha256 {hex} chunk_index {chunk_index} action_index {action_index} substep_index {substep_index} hold {}\n",
        hold.token()
    )
}

/// Check one canonical stamp line against `n_action_steps` and `S`.
pub fn check_stamp_line(line: &str, n_action_steps: u32, steps: u32) -> Result<(), ReceiverError> {
    let parsed = parse_stamp_line(line.strip_suffix('\n').unwrap_or(line))?;
    if parsed.action_index >= n_action_steps {
        return Err(ReceiverError::ActionIndex);
    }
    if parsed.substep_index >= steps {
        return Err(ReceiverError::SubstepIndex);
    }
    Ok(())
}

/// One parsed `ferromorphic-step 3` line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StampLine {
    pub epoch: u64,
    pub step: u64,
    pub dt_bits: u64,
    pub mode: &'static str,
    pub binding_sha256: [u8; 32],
    pub chunk_index: u64,
    pub action_index: u32,
    pub substep_index: u32,
    pub hold: Hold,
}

/// Parse a canonical `ferromorphic-step 3` stream. Syntax only.
pub fn parse_stamp_stream(text: &str) -> Result<Vec<StampLine>, ReceiverError> {
    if text.is_empty() || !text.ends_with('\n') {
        return Err(ReceiverError::StampLine);
    }
    let mut lines = text[..text.len() - 1].split('\n');
    if lines.next() != Some(STEP_STAMP_HEADER) {
        return Err(ReceiverError::StampLine);
    }
    let mut out = Vec::new();
    for line in lines {
        out.push(parse_stamp_line(line)?);
    }
    if out.is_empty() {
        return Err(ReceiverError::StampLine);
    }
    Ok(out)
}

fn parse_stamp_line(line: &str) -> Result<StampLine, ReceiverError> {
    const KEYS: [&str; 9] = [
        "epoch",
        "step",
        "dt_bits",
        "mode",
        "binding_sha256",
        "chunk_index",
        "action_index",
        "substep_index",
        "hold",
    ];
    let parts: Vec<&str> = line.split(' ').collect();
    if parts.len() != 18 {
        return Err(ReceiverError::StampLine);
    }
    for (i, key) in KEYS.iter().enumerate() {
        if parts[2 * i] != *key || parts[2 * i + 1].is_empty() {
            return Err(ReceiverError::StampLine);
        }
    }
    let epoch = parse_u64(parts[1])?;
    let step = parse_u64(parts[3])?;
    if parts[5].len() != 16
        || !parts[5]
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        return Err(ReceiverError::StampLine);
    }
    let dt_bits = u64::from_str_radix(parts[5], 16).map_err(|_| ReceiverError::StampLine)?;
    let mode = match parts[7] {
        "clocked" => "clocked",
        "event" => "event",
        _ => return Err(ReceiverError::StampLine),
    };
    if parts[9].len() != 64
        || !parts[9]
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        return Err(ReceiverError::StampLine);
    }
    let mut binding_sha256 = [0u8; 32];
    for (i, slot) in binding_sha256.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&parts[9][i * 2..i * 2 + 2], 16)
            .map_err(|_| ReceiverError::StampLine)?;
    }
    let chunk_index = parse_u64(parts[11])?;
    let action_index = u32::try_from(parse_u64(parts[13])?).map_err(|_| ReceiverError::Overflow)?;
    let substep_index =
        u32::try_from(parse_u64(parts[15])?).map_err(|_| ReceiverError::Overflow)?;
    let hold = match parts[17] {
        "none" => Hold::None,
        "exhausted" => Hold::Exhausted,
        "late" => Hold::Late,
        "stale" => Hold::Stale,
        _ => return Err(ReceiverError::StampLine),
    };
    Ok(StampLine {
        epoch,
        step,
        dt_bits,
        mode,
        binding_sha256,
        chunk_index,
        action_index,
        substep_index,
        hold,
    })
}

fn parse_u64(text: &str) -> Result<u64, ReceiverError> {
    if text.is_empty()
        || (text.len() > 1 && text.starts_with('0'))
        || !text.bytes().all(|c| c.is_ascii_digit())
    {
        return Err(ReceiverError::StampLine);
    }
    text.parse().map_err(|_| ReceiverError::StampLine)
}

/// Verify a `ferromorphic-step 3` stream against the envelope and the bindings
/// accepted in that episode.
///
/// The newest accepted binding is the only one applied. A line that falls back
/// to an older binding drops `chunk_index` and is refused.
pub fn verify_stamp_stream(
    envelope: &EpisodeEnvelopeV2,
    accepted: &[AcceptedBinding],
    text: &str,
) -> Result<Vec<StampLine>, ReceiverError> {
    let lines = parse_stamp_stream(text)?;
    let steps = u32::try_from(envelope.steps_per_action()).map_err(|_| ReceiverError::Overflow)?;
    let mut last_none: Option<(u64, u32, u32)> = None;
    let mut applied: Option<([u8; 32], u64, u32)> = None;
    for (n, line) in lines.iter().enumerate() {
        if line.epoch != envelope.epoch() || line.dt_bits != envelope.dt_bits() {
            return Err(ReceiverError::StampLine);
        }
        if n > 0 && line.step != lines[n - 1].step + 1 {
            return Err(ReceiverError::StampLine);
        }
        let Some(record) = accepted.iter().find(|a| a.sha256 == line.binding_sha256) else {
            return Err(ReceiverError::StampLine);
        };
        if line.chunk_index != record.binding.chunk_index() {
            return Err(ReceiverError::StampLine);
        }
        if line.action_index >= record.binding.n_action_steps() {
            return Err(ReceiverError::ActionIndex);
        }
        if line.substep_index >= steps {
            return Err(ReceiverError::SubstepIndex);
        }
        if u64::from(line.substep_index) != line.step % u64::from(steps) {
            return Err(ReceiverError::StampLine);
        }
        let covering = newest_covering(envelope, accepted, line.step)?;
        if line.hold == Hold::None {
            let triple = (line.chunk_index, line.action_index, line.substep_index);
            if last_none.is_some_and(|prev| triple <= prev) {
                return Err(ReceiverError::StampLine);
            }
            last_none = Some(triple);
            let Some((sha, chunk, action)) = covering else {
                return Err(ReceiverError::StampLine);
            };
            if sha != line.binding_sha256
                || chunk != line.chunk_index
                || action != line.action_index
            {
                return Err(ReceiverError::StampLine);
            }
            applied = Some((line.binding_sha256, line.chunk_index, line.action_index));
        } else {
            if covering.is_some() {
                return Err(ReceiverError::StampLine);
            }
            let Some(last) = applied else {
                return Err(ReceiverError::NoBinding);
            };
            if last != (line.binding_sha256, line.chunk_index, line.action_index) {
                return Err(ReceiverError::StampLine);
            }
        }
    }
    Ok(lines)
}

fn newest_covering(
    envelope: &EpisodeEnvelopeV2,
    accepted: &[AcceptedBinding],
    step: u64,
) -> Result<Option<([u8; 32], u64, u32)>, ReceiverError> {
    let Some(record) = accepted.iter().rev().find(|a| a.accepted_at <= step) else {
        return Ok(None);
    };
    let plant = plant_of(envelope, step)?;
    let end = add_periods(
        record.binding.t0(),
        record.binding.n_action_steps(),
        envelope.period(),
    )?;
    if rational_lt(plant, record.binding.t0())? || !plant_lt_end(plant, end)? {
        return Ok(None);
    }
    let action = action_index(plant, record.binding.t0(), envelope.period())?;
    Ok(Some((record.sha256, record.binding.chunk_index(), action)))
}

fn step_of(envelope: &EpisodeEnvelopeV2, plant: NsRational) -> Result<u64, ReceiverError> {
    let origin = Wide {
        num: u128::from(envelope.origin_ns()),
        den: 1,
    };
    let offset = sub(wide(plant), origin)?;
    let num = mul(offset.num, u128::from(envelope.dt().den()))?;
    let den = mul(offset.den, u128::from(envelope.dt().num_ns()))?;
    if den == 0 || num % den != 0 {
        return Err(ReceiverError::StampLine);
    }
    u64::try_from(num / den).map_err(|_| ReceiverError::Overflow)
}

fn plant_of(envelope: &EpisodeEnvelopeV2, step: u64) -> Result<NsRational, ReceiverError> {
    let dt = envelope.dt();
    let add = u128::from(step)
        .checked_mul(u128::from(dt.num_ns()))
        .ok_or(ReceiverError::Overflow)?;
    let num = u128::from(envelope.origin_ns())
        .checked_mul(u128::from(dt.den()))
        .and_then(|base| base.checked_add(add))
        .ok_or(ReceiverError::Overflow)?;
    let den = u128::from(dt.den());
    let g = gcd_u128(num, den);
    let num = u64::try_from(num / g).map_err(|_| ReceiverError::Overflow)?;
    let den = u64::try_from(den / g).map_err(|_| ReceiverError::Overflow)?;
    NsRational::try_new(num, den).map_err(|_| ReceiverError::Overflow)
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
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
