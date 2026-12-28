#!/usr/bin/env bash
# Install the contract-off compiler stack that produced libmujoco
# 64156abef7859ac3cedfa4f589c318ff642d1d5d8d0e078efabff21ab02040bc.
#
# ubuntu-24.04 runner image 20261129.29.1 still ships gcc-14 / g++-14 /
# libstdc++6 14.2.0-4ubuntu2~24.04.1, Clang 18.1.3, and CMake 3.31.6.
# After apt-get update, apt-get install upgrades that gcc-14 stack to
# 14.2.0-4ubuntu2~24.04.2. The rebuilt library stays 4981136 bytes and
# hashes to fe27fb0ca1c43a0fd2afd79bd8f374831012481b53a1b319b2c50eb301a82514.
# ~24.04.1 is no longer in the live noble-updates index, so this script
# installs from the Ubuntu snapshot of 2026-11-27, the last green 3.13
# contract-off run on main. apt is isolated to that snapshot so the
# GitHub azure.archive.ubuntu.com mirror cannot pull ~24.04.2.
# Every installed gcc-14 binary is pinned, including the runtime libs
# that share gcc-14-base, so a later image that ships ~24.04.2 can still
# be brought back to the pin.
set -euo pipefail

SNAP=20261127T000000Z
GCC_VER=14.2.0-4ubuntu2~24.04.1
KEYRING=/usr/share/keyrings/ubuntu-archive-keyring.gpg

if [[ ! -f "$KEYRING" ]]; then
  echo "missing Ubuntu archive keyring: $KEYRING" >&2
  exit 1
fi

src="$(mktemp -d)"
trap 'rm -rf "$src"' EXIT
cat > "$src/ubuntu.sources" <<EOF
Types: deb
URIs: https://snapshot.ubuntu.com/ubuntu/${SNAP}
Suites: noble noble-updates noble-backports noble-security
Components: main universe restricted multiverse
Signed-By: ${KEYRING}
EOF

apt_snapshot() {
  sudo apt-get \
    -o Dir::Etc::SourceList=/dev/null \
    -o Dir::Etc::SourceParts="$src" \
    -o APT::Get::List-Cleanup=0 \
    "$@"
}

apt_snapshot update

mapfile -t gcc_pkgs < <(
  dpkg-query -W -f='${Package}\t${source:Package}\n' \
    | awk -F '\t' '$2 == "gcc-14" { print $1 }'
)
pins=()
for pkg in g++-14 gcc-14 libstdc++6 libstdc++-14-dev libgcc-14-dev gcc-14-base "${gcc_pkgs[@]}"; do
  pins+=("${pkg}=${GCC_VER}")
done

apt_snapshot install -y --allow-downgrades \
  clang-18 \
  cmake \
  python3-venv \
  "${pins[@]}"

sudo update-alternatives --install /usr/bin/clang clang /usr/bin/clang-18 100
sudo update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-18 100

echo "Ubuntu snapshot ${SNAP}"
dpkg-query -W clang-18 cmake g++-14 gcc-14 libstdc++6 libstdc++-14-dev libgcc-14-dev gcc-14-base
clang-18 --version | head -1
cmake --version | head -1

for pkg in g++-14 gcc-14 libstdc++6 libstdc++-14-dev libgcc-14-dev gcc-14-base; do
  got="$(dpkg-query -W -f='${Version}' "$pkg")"
  if [[ "$got" != "$GCC_VER" ]]; then
    echo "$pkg is $got; contract-off pin needs $GCC_VER" >&2
    exit 1
  fi
done
