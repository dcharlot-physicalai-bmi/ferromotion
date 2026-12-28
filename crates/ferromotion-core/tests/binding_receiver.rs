//! Binding receiver over the v3 two-chunk sequence and the refusal classes.

use ferromotion_core::{
    BindingReceiver, ChunkBinding, EpisodeEnvelopeV2, Hold, NsRational, ReceiverError,
    decode_action_chunk_v3, digest_sha256,
};

fn fixture(name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/acceptance/contracts/fixtures/ferric-b9fd759")
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()))
}

fn hexes(text: &str) -> Vec<String> {
    let pat = "\"canonical_hex\": \"";
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find(pat) {
        let start = at + pat.len();
        let end = rest[start..].find('"').unwrap();
        out.push(rest[start..start + end].to_string());
        rest = &rest[start + end..];
    }
    out
}

fn from_hex(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

fn rat(num: u64, den: u64) -> NsRational {
    NsRational::try_new(num, den).unwrap()
}

fn envelope() -> EpisodeEnvelopeV2 {
    let mut nonce = [0u8; 32];
    for (i, byte) in nonce.iter_mut().enumerate() {
        *byte = i as u8;
    }
    EpisodeEnvelopeV2::try_new(1, rat(5_000_000, 3), rat(100_000_000, 3), 0, nonce).unwrap()
}

fn binding(
    env: &EpisodeEnvelopeV2,
    index: u64,
    t0: NsRational,
    n: u32,
    bytes: &[u8],
) -> ChunkBinding {
    let (_, digest) = decode_action_chunk_v3(bytes).unwrap();
    ChunkBinding::for_envelope(env, index, t0, n, digest)
}

fn plant_at(substep: u64) -> NsRational {
    // origin 0, dt 5000000/3 ns. substep * dt, reduced.
    let num = substep * 5_000_000;
    let den = 3u64;
    let g = gcd(num, den);
    rat(num / g, den / g)
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[test]
fn two_chunk_sequence_stamps_every_substep_and_pins_the_stream() {
    let env = envelope();
    let text = fixture("smolvla-chunk-v3-sequence.json");
    let bodies: Vec<Vec<u8>> = hexes(&text).iter().map(|h| from_hex(h)).collect();
    assert_eq!(
        digest_sha256(&bodies[0]),
        "7700ea35fbdc35587a111acb1dd605826fb21088da84ec17613af8598799c1c7"
    );
    assert_eq!(
        digest_sha256(&bodies[1]),
        "516bb02fe060793533d079c60987137f6a659226852a2cd58b893cb39bf943ba"
    );
    let mut rx = BindingReceiver::new(env);
    let b0 = binding(rx.envelope(), 0, rat(0, 1), 1, &bodies[0]);
    assert_eq!(rx.accept(&b0, &bodies[0], rat(0, 1)).unwrap(), 0);
    let mut lines = String::new();
    for s in 0..20 {
        let step = rx
            .substep(plant_at(s), rx.envelope().episode_nonce())
            .unwrap();
        assert_eq!(step.hold, Hold::None);
        assert!(step.line.ends_with('\n'));
        assert!(step.line.starts_with("epoch 1 step "));
        assert!(step.line.ends_with(" none\n"));
        assert!(
            step.line
                .contains(&format!(" substep_index {s} hold none\n"))
        );
        lines.push_str(&step.line);
    }
    let b1 = binding(rx.envelope(), 1, rat(100_000_000, 3), 1, &bodies[1]);
    assert_eq!(rx.accept(&b1, &bodies[1], rat(100_000_000, 3)).unwrap(), 0);
    for s in 0..20 {
        let step = rx
            .substep(plant_at(20 + s), rx.envelope().episode_nonce())
            .unwrap();
        assert_eq!(step.hold, Hold::None);
        assert!(step.line.contains(&format!(
            " chunk_index 1 action_index 0 substep_index {s} hold none\n"
        )));
        lines.push_str(&step.line);
    }
    let mut stream = String::from("ferromorphic-step 3\n");
    stream.push_str(&lines);
    assert_eq!(rx.stamp_bytes(), stream.as_bytes());
    assert_eq!(
        digest_sha256(rx.stamp_bytes()),
        digest_sha256(stream.as_bytes())
    );
    assert_eq!(lines.lines().count(), 40);
}

#[test]
fn partly_elapsed_chunk_starts_at_the_covering_action() {
    let env = envelope();
    let text = fixture("smolvla-chunk-v3-real-noise.json");
    let body = from_hex(&hexes(&text)[0]);
    let (chunk, _) = decode_action_chunk_v3(&body).unwrap();
    assert_eq!(chunk.n_action_steps, 50);
    let mut rx = BindingReceiver::new(env);
    let t0 = rat(chunk.t0_num_ns, chunk.t0_den);
    let bind = binding(rx.envelope(), 0, t0, 50, &body);
    // Three periods after t0: t0 + 3 * period = 100000000/3 + 300000000/3 = 400000000/3.
    let plant = rat(400_000_000, 3);
    assert_eq!(rx.accept(&bind, &body, plant).unwrap(), 3);
    let step = rx.substep(plant, rx.envelope().episode_nonce()).unwrap();
    assert_eq!(step.hold, Hold::None);
    assert!(step.line.contains(" action_index 3 "));
    assert_eq!(step.target, chunk.values[18..24]);
}

#[test]
fn hold_transitions_and_nonce_boundary() {
    let env = envelope();
    let text = fixture("smolvla-chunk-v3-sequence.json");
    let bodies: Vec<Vec<u8>> = hexes(&text).iter().map(|h| from_hex(h)).collect();
    let mut rx = BindingReceiver::new(env);
    assert_eq!(
        rx.substep(rat(0, 1), rx.envelope().episode_nonce()),
        Err(ReceiverError::NoBinding)
    );
    let b0 = binding(rx.envelope(), 0, rat(0, 1), 1, &bodies[0]);
    rx.accept(&b0, &bodies[0], rat(0, 1)).unwrap();
    rx.substep(rat(0, 1), rx.envelope().episode_nonce())
        .unwrap();

    // After the chunk ends, with no new binding, the hold is exhausted.
    let after = rat(100_000_000, 3);
    let held = rx.substep(after, rx.envelope().episode_nonce()).unwrap();
    assert_eq!(held.hold, Hold::Exhausted);
    assert!(held.line.ends_with(" exhausted\n"));

    // A late presentation is refused, and the next uncovered substep is late.
    let mut rx = BindingReceiver::new(envelope());
    let b1 = binding(rx.envelope(), 0, rat(100_000_000, 3), 1, &bodies[1]);
    rx.accept(&b1, &bodies[1], rat(100_000_000, 3)).unwrap();
    rx.substep(rat(100_000_000, 3), rx.envelope().episode_nonce())
        .unwrap();
    let earlier = binding(rx.envelope(), 1, rat(0, 1), 1, &bodies[0]);
    assert_eq!(
        rx.accept(&earlier, &bodies[0], rat(200_000_000, 3)),
        Err(ReceiverError::Late)
    );
    let late_hold = rx
        .substep(rat(200_000_000, 3), rx.envelope().episode_nonce())
        .unwrap();
    assert_eq!(late_hold.hold, Hold::Late);

    // Stale: t0 + n*period <= plant at acceptance.
    let mut rx = BindingReceiver::new(envelope());
    let b0 = binding(rx.envelope(), 0, rat(0, 1), 1, &bodies[0]);
    assert_eq!(
        rx.accept(&b0, &bodies[0], rat(100_000_000, 3)),
        Err(ReceiverError::Stale)
    );
    // No accepted chunk yet, so a substep is still NoBinding, not a stale hold.
    assert_eq!(
        rx.substep(rat(100_000_000, 3), rx.envelope().episode_nonce()),
        Err(ReceiverError::NoBinding)
    );
    rx.accept(&b0, &bodies[0], rat(0, 1)).unwrap();
    rx.substep(rat(0, 1), rx.envelope().episode_nonce())
        .unwrap();
    let b1 = binding(rx.envelope(), 1, rat(100_000_000, 3), 1, &bodies[1]);
    assert_eq!(
        rx.accept(&b1, &bodies[1], rat(200_000_000, 3)),
        Err(ReceiverError::Stale)
    );
    let stale_hold = rx
        .substep(rat(200_000_000, 3), rx.envelope().episode_nonce())
        .unwrap();
    assert_eq!(stale_hold.hold, Hold::Stale);

    let mut other = [0u8; 32];
    other[0] = 9;
    assert_eq!(rx.substep(rat(0, 1), other), Err(ReceiverError::NoBinding));
}

#[test]
fn chunk_authentication_refusal_vectors() {
    let env = envelope();
    let text = fixture("smolvla-chunk-v3-sequence.json");
    let bodies: Vec<Vec<u8>> = hexes(&text).iter().map(|h| from_hex(h)).collect();
    let mut rx = BindingReceiver::new(env);
    let b0 = binding(rx.envelope(), 0, rat(0, 1), 1, &bodies[0]);

    assert_eq!(
        rx.accept(&b0, &bodies[0][..10], rat(0, 1)),
        Err(ReceiverError::ChunkTruncated)
    );
    let mut bad_magic = bodies[0].clone();
    bad_magic[0] ^= 1;
    assert_eq!(
        rx.accept(&b0, &bad_magic, rat(0, 1)),
        Err(ReceiverError::ChunkMagic)
    );
    let mut bad_version = bodies[0].clone();
    bad_version[22] = 2;
    assert_eq!(
        rx.accept(&b0, &bad_version, rat(0, 1)),
        Err(ReceiverError::ChunkVersion)
    );
    let mut truncated = bodies[0].clone();
    truncated.pop();
    assert_eq!(
        rx.accept(&b0, &truncated, rat(0, 1)),
        Err(ReceiverError::ChunkTruncated)
    );
    assert_eq!(
        rx.accept(&b0, &bodies[1], rat(0, 1)),
        Err(ReceiverError::ChunkHashMismatch)
    );

    // Binding names chunk 0's hash but chunk 1's t0. The grid index differs.
    let crossed = ChunkBinding::for_envelope(
        rx.envelope(),
        0,
        rat(100_000_000, 3),
        1,
        decode_action_chunk_v3(&bodies[0]).unwrap().1,
    );
    assert_eq!(
        rx.accept(&crossed, &bodies[0], rat(0, 1)),
        Err(ReceiverError::GridIndexNotChunk)
    );

    let wrong_period = ChunkBinding::try_new(
        rx.envelope().sha256(),
        1,
        0,
        rat(0, 1),
        rat(20_000_000, 1),
        1,
        decode_action_chunk_v3(&bodies[0]).unwrap().1,
    )
    .unwrap();
    assert_eq!(
        rx.accept(&wrong_period, &bodies[0], rat(0, 1)),
        Err(ReceiverError::ChunkBadPeriod)
    );

    // t0 denominator 0 cannot be a binding rational; a chunk whose t0 is unreduced
    // is refused by the decoder and mapped to ChunkBadT0.
    let mut bad_t0 = bodies[0].clone();
    // t0_den sits after t0_num. Find the 0/1 encoding: num 0, den 1.
    let needle = [0u8, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];
    let at = bad_t0
        .windows(needle.len())
        .position(|w| w == needle)
        .unwrap();
    bad_t0[at + 8] = 0;
    let broken = ChunkBinding::for_envelope(
        rx.envelope(),
        0,
        rat(0, 1),
        1,
        decode_action_chunk_v3(&bodies[0]).unwrap().1,
    );
    assert_eq!(
        rx.accept(&broken, &bad_t0, rat(0, 1)),
        Err(ReceiverError::ChunkBadT0)
    );
}
