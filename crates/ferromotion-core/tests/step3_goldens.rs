//! Authoritative `ferromorphic-step 3` SO-100 goldens from ferromorphic `00c9eb00`.

use ferromotion_core::{
    BindingReceiver, ChunkBinding, EpisodeEnvelopeV2, Hold, NsRational, ReceiverError,
    decode_action_chunk_v3, digest_sha256, verify_stamp_stream,
};

fn read(rel: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()))
}

fn text(rel: &str) -> String {
    String::from_utf8(read(rel)).unwrap()
}

fn hexes(doc: &str) -> Vec<Vec<u8>> {
    let pat = "\"canonical_hex\": \"";
    let mut out = Vec::new();
    let mut rest = doc;
    while let Some(at) = rest.find(pat) {
        let start = at + pat.len();
        let end = rest[start..].find('"').unwrap();
        let hex = &rest[start..start + end];
        out.push(
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect(),
        );
        rest = &rest[start + end..];
    }
    out
}

fn rat(num: u64, den: u64) -> NsRational {
    NsRational::try_new(num, den).unwrap()
}

fn plant(step: u64) -> NsRational {
    let num = step * 5_000_000;
    if num == 0 {
        return rat(0, 1);
    }
    let mut a = num;
    let mut b = 3u64;
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    rat(num / a, 3 / a)
}

fn envelope() -> EpisodeEnvelopeV2 {
    EpisodeEnvelopeV2::from_text(&text(
        "../../docs/acceptance/contracts/fixtures/ferromorphic-30812e26/episode-v2-30hz.txt",
    ))
    .unwrap()
}

fn binding(name: &str) -> ChunkBinding {
    ChunkBinding::from_text(&text(&format!(
        "../../docs/acceptance/contracts/fixtures/ferromorphic-05bbbf53/{name}"
    )))
    .unwrap()
}

fn sequence() -> Vec<Vec<u8>> {
    hexes(&text(
        "../../docs/acceptance/contracts/fixtures/ferric-b9fd759/smolvla-chunk-v3-sequence.json",
    ))
}

fn golden(name: &str) -> Vec<u8> {
    read(&format!(
        "../../docs/acceptance/contracts/fixtures/ferromorphic-00c9eb00/{name}"
    ))
}

fn stamp_range(rx: &mut BindingReceiver, start: u64, count: u64) {
    for step in start..start + count {
        rx.substep(plant(step), rx.envelope().episode_nonce())
            .unwrap();
    }
}

#[test]
fn step3_goldens_are_pinned_reproduced_and_verified() {
    let pins = [
        (
            "step3-so100-sequence.txt",
            11480usize,
            "ce1caecf8b185c25d01cc211eced0ec9e32c3f8ef3d5aec8830683e1df639145",
        ),
        (
            "step3-so100-late.txt",
            11380,
            "ab6e13b03cde175bb8d850c585d618ca279bdd42967a65c504258db4cc5ca692",
        ),
        (
            "step3-so100-stale.txt",
            11500,
            "32210b90457834b02dab3011968f9fbd5d8cffb7180a98ef570c6b871e7ecfad",
        ),
        (
            "step3-so100-partial-overlap.txt",
            3810,
            "e70978de0b20a073bf7cf901f98e98ec21b5b61fda657ab5cc59391fdc8bd715",
        ),
    ];
    for (name, len, sha) in pins {
        let bytes = golden(name);
        assert_eq!(bytes.len(), len, "{name}");
        assert_eq!(digest_sha256(&bytes), sha, "{name}");
    }

    let bodies = sequence();
    let b0 = binding("chunk-binding-v1-so100-sequence-0.txt");
    let b1 = binding("chunk-binding-v1-so100-sequence-1.txt");

    let mut sequence_rx = BindingReceiver::new(envelope());
    sequence_rx.accept(&b0, &bodies[0], plant(0)).unwrap();
    stamp_range(&mut sequence_rx, 0, 20);
    sequence_rx.accept(&b1, &bodies[1], plant(20)).unwrap();
    stamp_range(&mut sequence_rx, 20, 40);
    let sequence_golden = golden("step3-so100-sequence.txt");
    assert_eq!(sequence_rx.stamp_bytes(), sequence_golden.as_slice());
    assert_eq!(
        digest_sha256(sequence_rx.stamp_bytes()),
        "ce1caecf8b185c25d01cc211eced0ec9e32c3f8ef3d5aec8830683e1df639145"
    );
    verify_stamp_stream(
        sequence_rx.envelope(),
        sequence_rx.accepted_bindings(),
        std::str::from_utf8(sequence_rx.stamp_bytes()).unwrap(),
    )
    .unwrap();

    let mut late_rx = BindingReceiver::new(envelope());
    late_rx.accept(&b0, &bodies[0], plant(0)).unwrap();
    stamp_range(&mut late_rx, 0, 20);
    late_rx.accept(&b1, &bodies[1], plant(20)).unwrap();
    stamp_range(&mut late_rx, 20, 20);
    let late = ChunkBinding::for_envelope(
        late_rx.envelope(),
        2,
        rat(0, 1),
        1,
        decode_action_chunk_v3(&bodies[0]).unwrap().1,
    );
    assert_eq!(
        late_rx.accept(&late, &bodies[0], plant(40)),
        Err(ReceiverError::Late)
    );
    stamp_range(&mut late_rx, 40, 20);
    let late_golden = golden("step3-so100-late.txt");
    assert_eq!(late_rx.stamp_bytes(), late_golden.as_slice());
    assert_eq!(
        digest_sha256(late_rx.stamp_bytes()),
        "ab6e13b03cde175bb8d850c585d618ca279bdd42967a65c504258db4cc5ca692"
    );
    verify_stamp_stream(
        late_rx.envelope(),
        late_rx.accepted_bindings(),
        std::str::from_utf8(late_rx.stamp_bytes()).unwrap(),
    )
    .unwrap();

    let mut stale_rx = BindingReceiver::new(envelope());
    stale_rx.accept(&b0, &bodies[0], plant(0)).unwrap();
    stamp_range(&mut stale_rx, 0, 40);
    assert_eq!(
        stale_rx.accept(&b1, &bodies[1], plant(40)),
        Err(ReceiverError::Stale)
    );
    stamp_range(&mut stale_rx, 40, 20);
    let stale_golden = golden("step3-so100-stale.txt");
    assert_eq!(stale_rx.stamp_bytes(), stale_golden.as_slice());
    assert_eq!(
        digest_sha256(stale_rx.stamp_bytes()),
        "32210b90457834b02dab3011968f9fbd5d8cffb7180a98ef570c6b871e7ecfad"
    );
    verify_stamp_stream(
        stale_rx.envelope(),
        stale_rx.accepted_bindings(),
        std::str::from_utf8(stale_rx.stamp_bytes()).unwrap(),
    )
    .unwrap();

    let real = hexes(&text(
        "../../docs/acceptance/contracts/fixtures/ferric-b9fd759/smolvla-chunk-v3-real-noise.json",
    ))
    .into_iter()
    .next()
    .unwrap();
    let real_binding = binding("chunk-binding-v1-so100-real-noise.txt");
    let mut partial_rx = BindingReceiver::new(envelope());
    for step in 0..25 {
        assert_eq!(
            partial_rx.substep(plant(step), partial_rx.envelope().episode_nonce()),
            Err(ReceiverError::NoBinding)
        );
    }
    assert!(partial_rx.stamp_bytes().is_empty());
    partial_rx.accept(&real_binding, &real, plant(25)).unwrap();
    stamp_range(&mut partial_rx, 25, 20);
    let partial_golden = golden("step3-so100-partial-overlap.txt");
    assert_eq!(partial_rx.stamp_bytes(), partial_golden.as_slice());
    assert_eq!(
        digest_sha256(partial_rx.stamp_bytes()),
        "e70978de0b20a073bf7cf901f98e98ec21b5b61fda657ab5cc59391fdc8bd715"
    );
    verify_stamp_stream(
        partial_rx.envelope(),
        partial_rx.accepted_bindings(),
        std::str::from_utf8(partial_rx.stamp_bytes()).unwrap(),
    )
    .unwrap();

    // Mutations of the sequence golden are refused, including a chunk_index drop.
    let env = envelope();
    let accepted = sequence_rx.accepted_bindings();
    let original = std::str::from_utf8(&sequence_golden).unwrap();
    let dropped = original.replacen("chunk_index 1", "chunk_index 0", 1);
    assert_ne!(dropped, original);
    assert!(verify_stamp_stream(&env, accepted, &dropped).is_err());
    let upper = original.replacen("65d994c8", "65D994C8", 1);
    assert!(verify_stamp_stream(&env, accepted, &upper).is_err());
    let no_header = original.replacen("ferromorphic-step 3\n", "", 1);
    assert!(verify_stamp_stream(&env, accepted, &no_header).is_err());
    let bad_hold = original.replacen("hold none", "hold home", 1);
    assert!(verify_stamp_stream(&env, accepted, &bad_hold).is_err());
}

#[test]
fn a_shorter_newer_binding_does_not_fall_back_to_the_older_one() {
    // real-noise covers 50 actions from step 20. A later one-action binding is
    // not in the pinned chunks, so this case is checked on the verifier: a
    // stream that resumes chunk_index 0 after chunk_index 1 is refused.
    let bodies = sequence();
    let mut rx = BindingReceiver::new(envelope());
    let b0 = binding("chunk-binding-v1-so100-sequence-0.txt");
    let b1 = binding("chunk-binding-v1-so100-sequence-1.txt");
    rx.accept(&b0, &bodies[0], plant(0)).unwrap();
    stamp_range(&mut rx, 0, 20);
    rx.accept(&b1, &bodies[1], plant(20)).unwrap();
    stamp_range(&mut rx, 20, 20);
    let held = rx
        .substep(plant(40), rx.envelope().episode_nonce())
        .unwrap();
    assert_eq!(held.hold, Hold::Exhausted);
    assert!(held.line.contains(" chunk_index 1 "));
    let mut mutated = String::from_utf8(rx.stamp_bytes().to_vec()).unwrap();
    mutated = mutated.replacen(
        "chunk_index 1 action_index 0 substep_index 0 hold exhausted",
        "chunk_index 0 action_index 0 substep_index 0 hold none",
        1,
    );
    assert!(verify_stamp_stream(rx.envelope(), rx.accepted_bindings(), &mutated).is_err());
    let _ = decode_action_chunk_v3(&bodies[0]).unwrap();
}
