//! Ferric chunk-v3 contract text at `d83fd527` and `22ed3029`.
//! Earlier contract pins and the version-2 pins stay.

use ferromotion_core::{
    FERRIC_CONTRACT_REVISION, FERRIC_EMPTY_FIXTURE_REVISION, FERRIC_V3_CONTRACT_BLOB,
    FERRIC_V3_CONTRACT_FLEET_REVISION, FERRIC_V3_CONTRACT_REVISION, FERRIC_V3_CONTRACT_SHA256,
    FERRIC_V3_CONTRACT_SHA256_BC5F67F0, FERRIC_V3_CONTRACT_SHA256_SUPERSEDED, digest_sha256,
};

fn bytes_at(rel: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()))
}

#[test]
fn ferric_v3_contract_matches_the_signed_off_bytes_and_the_v2_pins_stay() {
    assert_eq!(
        FERRIC_CONTRACT_REVISION,
        "3ee11c015e3478c7c4aa0409499346f79ab1c8ce"
    );
    assert_eq!(
        FERRIC_EMPTY_FIXTURE_REVISION,
        "c05228929efc3bcb4210b475dd959370fa69893a"
    );
    assert_eq!(
        FERRIC_V3_CONTRACT_REVISION,
        "d83fd527c7b339745c3cfb154897ac0c8fdbb711"
    );
    assert_eq!(
        FERRIC_V3_CONTRACT_FLEET_REVISION,
        "22ed3029dfe54e4218817ff1d6866bb8865a1c48"
    );
    assert_eq!(
        FERRIC_V3_CONTRACT_BLOB,
        "49830f24f60e013c4bbd46123d10e6bfbb8bb4d4"
    );
    assert_eq!(
        FERRIC_V3_CONTRACT_SHA256_SUPERSEDED,
        "22781a65693e08f184e4b9fbf870616ffcc8942ff4debf53264bcd7a2461f970"
    );
    assert_eq!(
        FERRIC_V3_CONTRACT_SHA256_BC5F67F0,
        "bc5f67f054b1a84226d0438f959750697fea7a9c9eeca417b134b39a3e5c19fd"
    );

    let bytes = bytes_at(
        "../../docs/acceptance/contracts/fixtures/ferric-d83fd527/smolvla-ferromotion-v3.md",
    );
    assert_eq!(bytes.len(), 25460);
    assert_eq!(digest_sha256(&bytes), FERRIC_V3_CONTRACT_SHA256);
    assert_eq!(
        FERRIC_V3_CONTRACT_SHA256,
        "9d8fe29d591336db92713585f40ab082fd07534c74c4fb962ee40d945ab1d5a0"
    );
    let prior = bytes_at(
        "../../docs/acceptance/contracts/fixtures/ferric-c567c4b8/smolvla-ferromotion-v3.md",
    );
    assert_eq!(digest_sha256(&prior), FERRIC_V3_CONTRACT_SHA256_SUPERSEDED);
    let oldest = bytes_at(
        "../../docs/acceptance/contracts/fixtures/ferric-9b0a2ffa/smolvla-ferromotion-v3.md",
    );
    assert_eq!(digest_sha256(&oldest), FERRIC_V3_CONTRACT_SHA256_BC5F67F0);

    let text = String::from_utf8(bytes).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[285], "## SO-100 profile clock");
    assert_eq!(
        lines[287],
        "The envelope itself carries any reduced period and any reduced dt. `ferromorphic-episode 2` does not refuse a different pair."
    );
    assert_eq!(
        lines[289],
        "The ferric SO-100 profile is what refuses anything else. For this profile the only legal clock is 30 Hz with 20 substeps. `period_num_ns / period_den` is `100000000/3`. `dt_num_ns / dt_den` is `5000000/3`, which is that period divided by 20. Both fractions are already reduced (`gcd` with 3 is 1). Any other period or dt is refused."
    );
    assert!(text.contains("`hold`: one of `none`, `exhausted`, `late`, or `stale`."));
    assert!(text.contains("A step before the first accepted chunk in an episode is refused (`NoBinding`) and is not stamped (`home` is retired)."));
}
