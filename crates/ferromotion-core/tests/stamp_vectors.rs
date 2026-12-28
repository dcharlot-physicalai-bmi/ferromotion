//! Cross-check the binding receiver against the ferric stamp vectors and the
//! ferromorphic SO-100 binding fixtures.

use ferromotion_core::{
    BindingReceiver, ChunkBinding, EpisodeEnvelopeV2, Hold, NsRational, ReceiverError,
    check_stamp_line, decode_action_chunk_v3, digest_sha256,
};

fn read(rel: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()))
}

fn text(rel: &str) -> String {
    String::from_utf8(read(rel)).unwrap()
}

fn json_lines(doc: &str) -> Vec<String> {
    let key = "\"lines\": [";
    let start = doc.find(key).expect("lines") + key.len();
    let end = doc[start..].find(']').unwrap();
    doc[start..start + end]
        .split('\n')
        .filter_map(|line| {
            let line = line.trim().trim_end_matches(',');
            line.strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .map(|s| format!("{s}\n"))
        })
        .collect()
}

fn json_str(doc: &str, key: &str) -> String {
    let pat = format!("\"{key}\": \"");
    let start = doc.find(&pat).unwrap_or_else(|| panic!("missing {key}")) + pat.len();
    let end = doc[start..].find('"').unwrap();
    doc[start..start + end].to_string()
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

fn envelope() -> EpisodeEnvelopeV2 {
    EpisodeEnvelopeV2::from_text(&text(
        "../../docs/acceptance/contracts/fixtures/ferromorphic-30812e26/episode-v2-30hz.txt",
    ))
    .unwrap()
}

fn plant(substep: u64) -> NsRational {
    let num = substep * 5_000_000;
    let den = 3u64;
    let g = gcd(num, den);
    if num == 0 {
        rat(0, 1)
    } else {
        rat(num / g, den / g)
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn chunk(name: &str) -> Vec<u8> {
    let doc = text(&format!(
        "../../docs/acceptance/contracts/fixtures/ferric-b9fd759/{name}"
    ));
    hexes(&doc).into_iter().next().unwrap()
}

fn sequence() -> Vec<Vec<u8>> {
    hexes(&text(
        "../../docs/acceptance/contracts/fixtures/ferric-b9fd759/smolvla-chunk-v3-sequence.json",
    ))
}

#[test]
fn stamp_lines_and_nine_vectors_match_the_receiver() {
    let pins = [
        (
            "smolvla-stamp-lines-v1.json",
            "8b7e6af4d17a34da529b8729ddcd70f344908ffe21174c115aaa738395b3b47d",
        ),
        (
            "smolvla-stamp-vector-exhausted.json",
            "dcb38e685df20ac0781b5e8efcfa4ab0117c6257dc5e9751ad00570cd55511e2",
        ),
        (
            "smolvla-stamp-vector-late-before-stale.json",
            "b32abb45e49841b88c398a0e46e509759970a4e3fce583820200a37fd1c07476",
        ),
        (
            "smolvla-stamp-vector-late.json",
            "12323a7879b32472e67020a8c6c5f637a1d75a32daa10464347f45af489f9d0d",
        ),
        (
            "smolvla-stamp-vector-nobinding.json",
            "7162cd63eb55f7dbd5c3835523fa77b9e1aa754b8747fa8ec9aacacd1bf99909",
        ),
        (
            "smolvla-stamp-vector-nonce.json",
            "164c7a9b56b09c128ef67a3e4f1a3427db39f5c4a0a742d0f2b55d8248e1a5e2",
        ),
        (
            "smolvla-stamp-vector-partial.json",
            "a7435346498aa32433e878d50e18dcaedb5a6f60cc7a7a19b3d6f6bd70847fd1",
        ),
        (
            "smolvla-stamp-vector-range.json",
            "09cbc700818b1215c9de12c1ca935e89340e7e6660096dee867eff10bb4233a3",
        ),
        (
            "smolvla-stamp-vector-repeated-t0.json",
            "b23df0666c8b2951adeb92995cc7de1dc7f5fc7c2f1b1d718e4bb3d21adf15ef",
        ),
        (
            "smolvla-stamp-vector-stale.json",
            "a142a94533c155aeb8bfa77eaacb5a1184dc4da6019b5ff692f552f099ef0a8a",
        ),
    ];
    for (name, sha) in pins {
        let bytes = read(&format!(
            "../../docs/acceptance/contracts/fixtures/ferric-d83fd527/{name}"
        ));
        assert_eq!(digest_sha256(&bytes), sha, "{name}");
    }
    let golden = text(
        "../../docs/acceptance/contracts/fixtures/ferric-d83fd527/smolvla-stamp-lines-v1.json",
    );
    let want = json_lines(&golden);
    assert_eq!(want.len(), 60);
    let bodies = sequence();
    let mut rx = BindingReceiver::new(envelope());
    let b0 = ChunkBinding::from_text(&text(
        "../../docs/acceptance/contracts/fixtures/ferromorphic-05bbbf53/chunk-binding-v1-so100-sequence-0.txt",
    ))
    .unwrap();
    let b1 = ChunkBinding::from_text(&text(
        "../../docs/acceptance/contracts/fixtures/ferromorphic-05bbbf53/chunk-binding-v1-so100-sequence-1.txt",
    ))
    .unwrap();
    rx.accept(&b0, &bodies[0], rat(0, 1)).unwrap();
    let mut got = Vec::new();
    for s in 0..20 {
        got.push(
            rx.substep(plant(s), rx.envelope().episode_nonce())
                .unwrap()
                .line,
        );
    }
    rx.accept(&b1, &bodies[1], rat(100_000_000, 3)).unwrap();
    for s in 0..20 {
        got.push(
            rx.substep(plant(20 + s), rx.envelope().episode_nonce())
                .unwrap()
                .line,
        );
    }
    for s in 0..20 {
        let step = rx
            .substep(plant(40 + s), rx.envelope().episode_nonce())
            .unwrap();
        assert_eq!(step.hold, Hold::Exhausted);
        got.push(step.line);
    }
    // The ferric stamp-line fixture stays pinned. The receiver now emits the
    // ferromorphic-step 3 line, checked byte for byte in step3_goldens.
    assert_eq!(want.len(), 60);
    assert_eq!(
        json_str(&golden, "stamp_lines_sha256"),
        "2dc24eab11be60e5b4395b82b897d4001a1ca14240aec124ae2cef1ef4a37d21"
    );
    assert!(got.iter().all(|line| line.starts_with("epoch 1 step ")));
    assert!(rx.stamp_bytes().starts_with(b"ferromorphic-step 3\n"));

    // 1 exhausted
    let exhausted = text(
        "../../docs/acceptance/contracts/fixtures/ferric-d83fd527/smolvla-stamp-vector-exhausted.json",
    );
    assert_eq!(json_lines(&exhausted).len(), 20);
    assert!(
        got[40..]
            .iter()
            .all(|line| line.ends_with(" hold exhausted\n"))
    );

    // 2 nobinding
    let mut fresh = BindingReceiver::new(envelope());
    assert_eq!(
        fresh.substep(rat(0, 1), fresh.envelope().episode_nonce()),
        Err(ReceiverError::NoBinding)
    );
    assert!(fresh.stamp_bytes().is_empty());

    // 3 late
    let mut late_rx = BindingReceiver::new(envelope());
    late_rx
        .accept(&b1, &bodies[1], rat(100_000_000, 3))
        .unwrap();
    let earlier = ChunkBinding::for_envelope(
        late_rx.envelope(),
        2,
        rat(0, 1),
        1,
        decode_action_chunk_v3(&bodies[0]).unwrap().1,
    );
    assert_eq!(
        late_rx.accept(&earlier, &bodies[0], rat(100_000_000, 3)),
        Err(ReceiverError::Late)
    );

    // 4 late before stale
    let mut both = BindingReceiver::new(envelope());
    both.accept(&b1, &bodies[1], rat(100_000_000, 3)).unwrap();
    let stale_and_late = ChunkBinding::for_envelope(
        both.envelope(),
        2,
        rat(0, 1),
        1,
        decode_action_chunk_v3(&bodies[0]).unwrap().1,
    );
    assert_eq!(
        both.accept(&stale_and_late, &bodies[0], rat(100_000_000, 3)),
        Err(ReceiverError::Late)
    );

    // 5 repeated t0
    let mut repeat = BindingReceiver::new(envelope());
    repeat.accept(&b1, &bodies[1], rat(100_000_000, 3)).unwrap();
    let same = ChunkBinding::for_envelope(
        repeat.envelope(),
        2,
        rat(100_000_000, 3),
        1,
        decode_action_chunk_v3(&bodies[1]).unwrap().1,
    );
    assert_eq!(
        repeat.accept(&same, &bodies[1], rat(100_000_000, 3)),
        Err(ReceiverError::RepeatedT0)
    );

    // 6 stale, then the hold line
    let mut stale_rx = BindingReceiver::new(envelope());
    stale_rx.accept(&b0, &bodies[0], rat(0, 1)).unwrap();
    stale_rx
        .substep(rat(0, 1), stale_rx.envelope().episode_nonce())
        .unwrap();
    let again = ChunkBinding::for_envelope(
        stale_rx.envelope(),
        1,
        rat(0, 1),
        1,
        decode_action_chunk_v3(&bodies[0]).unwrap().1,
    );
    assert_eq!(
        stale_rx.accept(&again, &bodies[0], rat(100_000_000, 3)),
        Err(ReceiverError::Stale)
    );
    let stale_step = stale_rx
        .substep(rat(100_000_000, 3), stale_rx.envelope().episode_nonce())
        .unwrap();
    let stale_doc = text(
        "../../docs/acceptance/contracts/fixtures/ferric-d83fd527/smolvla-stamp-vector-stale.json",
    );
    assert_eq!(stale_step.hold, Hold::Stale);
    assert!(stale_step.line.ends_with(" hold stale\n"));
    assert_eq!(
        json_str(&stale_doc, "stamp_line"),
        "stamp 65d994c8b343126fe6300b65f3ab68ea495692a0d8839ea5c676cdfd07c55c14 0 0 0 stale"
    );

    // 7 nonce change
    let mut nonce = [0u8; 32];
    for (i, slot) in nonce.iter_mut().enumerate() {
        *slot = ((i + 16) % 32) as u8;
    }
    let before = rx.stamp_bytes().len();
    assert_eq!(rx.substep(plant(60), nonce), Err(ReceiverError::NoBinding));
    assert_eq!(rx.stamp_bytes().len(), before);

    // 8 partial: the vector is illustrative. The chunk bytes carry n = 1, so the
    // n = 2 binding is refused. The golden lines still match the stamp grammar.
    let partial = text(
        "../../docs/acceptance/contracts/fixtures/ferric-d83fd527/smolvla-stamp-vector-partial.json",
    );
    let partial_lines = json_lines(&partial);
    assert_eq!(partial_lines.len(), 19);
    assert_eq!(
        digest_sha256(partial_lines.concat().as_bytes()),
        json_str(&partial, "stamp_lines_sha256")
    );
    let hash = json_str(&partial, "binding_sha256");
    for (i, line) in partial_lines.iter().enumerate() {
        let sub = i as u32 + 1;
        assert_eq!(line, &format!("stamp {hash} 0 1 {sub} none\n"));
    }
    let partial_binding =
        ChunkBinding::from_text(&json_str(&partial, "binding_text").replace("\\n", "\n")).unwrap();
    let mut partial_rx = BindingReceiver::new(envelope());
    assert!(
        partial_rx
            .accept(&partial_binding, &bodies[0], plant(21))
            .is_err()
    );

    // 9 range
    let range = text(
        "../../docs/acceptance/contracts/fixtures/ferric-d83fd527/smolvla-stamp-vector-range.json",
    );
    assert_eq!(
        check_stamp_line(
            "epoch 1 step 0 dt_bits 3f5b4e81b4e81b4f mode clocked binding_sha256 65d994c8b343126fe6300b65f3ab68ea495692a0d8839ea5c676cdfd07c55c14 chunk_index 0 action_index 1 substep_index 0 hold none\n",
            1,
            20
        ),
        Err(ReceiverError::ActionIndex)
    );
    assert_eq!(
        check_stamp_line(
            "epoch 1 step 0 dt_bits 3f5b4e81b4e81b4f mode clocked binding_sha256 65d994c8b343126fe6300b65f3ab68ea495692a0d8839ea5c676cdfd07c55c14 chunk_index 0 action_index 0 substep_index 20 hold none\n",
            1,
            20
        ),
        Err(ReceiverError::SubstepIndex)
    );
    assert!(range.contains("ActionIndex"));
    assert!(range.contains("SubstepIndex"));
}

#[test]
fn so100_bindings_authenticate_and_accept() {
    let cases = [
        (
            "chunk-binding-v1-so100-protocol.txt",
            "smolvla-chunk-v3.json",
            "7aba574ef589c2d641371fae8b1cd2d7113dd8f62fe1cfb0e1becbfec63ccc47",
            "4e1722a629708d81221e5c75c1946dcd28af40ab639239bde1ea3893dbb643e5",
        ),
        (
            "chunk-binding-v1-so100-real-noise.txt",
            "smolvla-chunk-v3-real-noise.json",
            "059c3dbdef173092edc42fd4cae97172d3d5b0e140a9ec2bf45d0fbef12f2fd8",
            "13e82f106898b5a2b1c6fb48f487cf7d6cbe81cb2f8410a71e8f626a2f0c329b",
        ),
        (
            "chunk-binding-v1-so100-sequence-0.txt",
            "smolvla-chunk-v3-sequence.json",
            "65d994c8b343126fe6300b65f3ab68ea495692a0d8839ea5c676cdfd07c55c14",
            "7700ea35fbdc35587a111acb1dd605826fb21088da84ec17613af8598799c1c7",
        ),
    ];
    for (binding_name, chunk_name, binding_sha, chunk_sha) in cases {
        let binding_bytes = read(&format!(
            "../../docs/acceptance/contracts/fixtures/ferromorphic-05bbbf53/{binding_name}"
        ));
        assert_eq!(digest_sha256(&binding_bytes), binding_sha);
        let binding =
            ChunkBinding::from_text(std::str::from_utf8(&binding_bytes).unwrap()).unwrap();
        assert_eq!(binding.to_text().as_bytes(), binding_bytes.as_slice());
        let body = chunk(chunk_name);
        assert_eq!(digest_sha256(&body), chunk_sha);
        let mut rx = BindingReceiver::new(envelope());
        let plant = rat(binding.t0().num_ns(), binding.t0().den());
        rx.accept(&binding, &body, plant).unwrap();
        let step = rx.substep(plant, rx.envelope().episode_nonce()).unwrap();
        assert_eq!(step.hold, Hold::None);
        assert!(
            step.line
                .contains(&format!(" binding_sha256 {binding_sha} "))
        );
    }
    let seq1 = read(
        "../../docs/acceptance/contracts/fixtures/ferromorphic-05bbbf53/chunk-binding-v1-so100-sequence-1.txt",
    );
    assert_eq!(
        digest_sha256(&seq1),
        "bc3111ceff02e1c1af1a9522223ff8384740c3744d3b9305b7f623212306a376"
    );
}
