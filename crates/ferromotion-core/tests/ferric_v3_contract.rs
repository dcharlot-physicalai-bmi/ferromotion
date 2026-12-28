//! Ferric chunk-v3 contract text at `c567c4b8` and `104fb304`.
//! The version-2 pins stay. The superseded `bc5f67f0` file is not the pin.

use ferromotion_core::{
    digest_sha256, FERRIC_CONTRACT_REVISION, FERRIC_EMPTY_FIXTURE_REVISION, FERRIC_V3_CONTRACT_BLOB,
    FERRIC_V3_CONTRACT_FLEET_REVISION, FERRIC_V3_CONTRACT_REVISION, FERRIC_V3_CONTRACT_SHA256,
    FERRIC_V3_CONTRACT_SHA256_SUPERSEDED,
};

fn contract_bytes() -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/acceptance/contracts/fixtures/ferric-c567c4b8/smolvla-ferromotion-v3.md");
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
        "c567c4b89b51745969b5e7bbe0fc4b7e2f4bc15d"
    );
    assert_eq!(
        FERRIC_V3_CONTRACT_FLEET_REVISION,
        "104fb304c0a1b491fb8db511198e278a272fdfc1"
    );
    assert_eq!(
        FERRIC_V3_CONTRACT_BLOB,
        "7a12a18d3c31eda1526f4472144c19a6040fb28f"
    );
    assert_eq!(
        FERRIC_V3_CONTRACT_SHA256_SUPERSEDED,
        "bc5f67f054b1a84226d0438f959750697fea7a9c9eeca417b134b39a3e5c19fd"
    );

    let bytes = contract_bytes();
    assert_eq!(bytes.len(), 24268);
    assert_eq!(digest_sha256(&bytes), FERRIC_V3_CONTRACT_SHA256);
    assert_eq!(
        FERRIC_V3_CONTRACT_SHA256,
        "22781a65693e08f184e4b9fbf870616ffcc8942ff4debf53264bcd7a2461f970"
    );

    let text = String::from_utf8(bytes).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[269], "## SO-100 profile clock");
    assert_eq!(
        lines[271],
        "The envelope itself carries any reduced period and any reduced dt. `ferromorphic-episode 2` does not refuse a different pair."
    );
    assert_eq!(
        lines[273],
        "The ferric SO-100 profile is what refuses anything else. For this profile the only legal clock is 30 Hz with 20 substeps. `period_num_ns / period_den` is `100000000/3`. `dt_num_ns / dt_den` is `5000000/3`, which is that period divided by 20. Both fractions are already reduced (`gcd` with 3 is 1). Any other period or dt is refused."
    );
    assert!(text.contains("`hold`. One of `none`, `late`, or `stale`."));
    assert!(text.contains("A step before any accepted chunk is refused. It is not stamped."));
}
