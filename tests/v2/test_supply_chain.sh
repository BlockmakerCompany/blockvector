#!/usr/bin/env bash
# ============================================================================
# BlockVector v2.0.0 - T6.3.1 reproducible build & cryptographic attestation.
# 1) two isolated builds must be byte-identical
# 2) release bundle: SHA256SUMS + detached signature + CycloneDX SBOM + notes
# 3) independent verification in a fresh GPG home
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

VERSION=${T631_VERSION:-2.0.0}
fail() { echo "T6.3.1 FAIL: $1"; exit 1; }

bash scripts/verify_reproducible.sh || fail "reproducible build mismatch"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bv_supply.XXXXXX")
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT

bash scripts/release_sign.sh "$VERSION" "$tmp/dist" || fail "release bundle generation"

for f in "blockvector-linux-amd64" "SHA256SUMS" "SHA256SUMS.sig" \
         "SHA256SUMS.pem" "sbom-v$VERSION.cdx.json"; do
    [ -s "$tmp/dist/$f" ] || fail "bundle missing $f"
done

(cd "$tmp/dist" && sha256sum -c SHA256SUMS) || fail "checksum manifest"

export GNUPGHOME="$tmp/verify-gpg"
mkdir -p "$GNUPGHOME"
chmod 700 "$GNUPGHOME"
gpg --batch --import "$tmp/dist/SHA256SUMS.pem" >/dev/null 2>&1 \
    || fail "public key import"
gpg --batch --verify "$tmp/dist/SHA256SUMS.sig" "$tmp/dist/SHA256SUMS" \
    >/dev/null 2>&1 || fail "detached signature verification"

python3 - "$tmp/dist/sbom-v$VERSION.cdx.json" "$VERSION" <<'PY' || fail "SBOM"
import json, sys
doc = json.load(open(sys.argv[1]))
assert doc["bomFormat"] == "CycloneDX", doc.get("bomFormat")
assert doc["specVersion"] == "1.5", doc.get("specVersion")
assert doc["components"] == [], doc["components"]
assert doc["metadata"]["component"]["name"] == "blockvector"
assert doc["metadata"]["component"]["version"] == sys.argv[2]
print("SBOM: CycloneDX 1.5, zero runtime components")
PY

notes="$tmp/dist/RELEASE_NOTES_v$VERSION.md"
[ -s "$notes" ] || fail "release notes missing"
grep -qi "breaking" "$notes" || fail "release notes do not flag breaking changes"
grep -q "/v1/search" "$notes" || fail "release notes miss the /v1 route change"
grep -qi "Go runtime" "$notes" || fail "release notes miss the Go removal"

size=$(stat -c %s "$tmp/dist/blockvector-linux-amd64")
echo "release ELF size: $size bytes (reported for visibility; no byte budget)"
readelf -d "$tmp/dist/blockvector-linux-amd64" | grep -q NEEDED \
    && fail "release ELF has dynamic dependencies"
readelf -l "$tmp/dist/blockvector-linux-amd64" | grep -q INTERP \
    && fail "release ELF has a PT_INTERP"

echo "T6.3.1 PASS: reproducible amd64 build, signed SHA256SUMS, SBOM, notes"
