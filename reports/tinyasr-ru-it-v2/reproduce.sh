#!/bin/sh
# Use a trusted Tape checkout and local macOS speech runtime, plus the v2 .tzf.gz.
set -eu
[ "$#" -eq 3 ] || { echo "Usage: sh reproduce.sh TAPE_ROOT CANDIDATE.tzf.gz NEW_RESULTS_DIRECTORY" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
tape=$(cd "$1" && pwd)
base=$tape/.speech
mkdir "$3"
out=$(cd "$3" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/tape-asr-comparison.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
next=$work/candidate
mkdir -p "$next" "$work/scripts/diarization" "$work/integration" "$work/timing"
export BLOOD_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset TAPE_MIXED_FIXTURES TAPE_SPEECH_FIXTURES TAPE_SYNTHETIC_PROFILES TAPE_LLM_TEST_PORT
verify() {
    actual=$(shasum -a 256 < "$1" | cut -d ' ' -f1)
    [ "$actual" = "$2" ] || { echo "Unexpected SHA-256 for $1" >&2; exit 1; }
}
verify "$base/en-ru-uk.tzf" 93a098c8826cf91c36ecdcfb8b07a8687be23bdf7b69c4073edfa012b9924e36
verify "$2" 958637b6342deec87e18c991a19368440772367447c94f438f2d05c27f0515cf
gzip -dc "$2" > "$next/en-ru-uk.tzf"
verify "$next/en-ru-uk.tzf" 4edfacbfdcdc84450510b517172ef2244b6e1562eb85afbcb9e7c2ba3f05c8a8
for file in tape-asr tape-speakers silero_vad.onnx segment.onnx speaker.onnx tinylid.bin echo.onnx libonnxruntime.1.20.1.dylib libsherpa-onnx-c-api.dylib; do
    cp -p "$base/$file" "$next/"
done
cp "$tape/speech.blood" "$tape/speech_tests.blood" "$work/"
cp "$tape/scripts/diarization/fixtures.py" "$work/scripts/diarization/"
# The public 0.1.8 tree pins Blood 0.0.26. Only switch the test package pin in the scratch copy.
sed 's/0\.0\.26/0.0.29/g' "$tape/scripts/mixed-speech.py" > "$work/scripts/mixed-speech.py"
verify "$work/scripts/mixed-speech.py" 13291b92fe2cf1159c1213a485bc3fa598368b3fd014b7a89e06c3eb2019e439
python3 "$work/scripts/mixed-speech.py" --runtime "$base" --compare-dir "$next" > "$out/mixed.csv"
python3 "$here/unseen.py" "$work" "$base" "$next" > "$out/unseen.csv"
python3 "$here/score_mixed.py" "$out/mixed.csv" "$out/unseen.csv" > "$out/summary.json"

# Reuse only the fixture generation section. No enrollment or profile tests.
cd "$work/integration"
cp "$work/speech.blood" "$work/speech_tests.blood" .
sed 's/0\.0\.26/0.0.29/g' "$tape/scripts/speech-test.sh" > "$work/scripts/speech-test.sh"
verify "$work/scripts/speech-test.sh" 6b9a0f06cf583e2fb6ad9f43bd9ee9edd42f517662f4c17e01f32553d8ca4b15
sed -n '11,33p' "$work/scripts/speech-test.sh" > prepare.sh
sh -eu prepare.sh
for version in v1 v2; do
    runtime=$base
    if [ "$version" = v2 ]; then runtime=$next; fi
    TAPE_SPEECH_FIXTURES="$PWD" TAPE_SPEECH_DIR="$runtime" blood test --engine native --show-output --timeout 120 > "$out/int-$version.log" 2>&1
    tail -1 "$out/int-$version.log"
done
cd "$work/scripts"
python3 - "$work/timing" <<'PY'
import runpy, sys
from pathlib import Path
m = runpy.run_path("mixed-speech.py")
m["generate"](Path(sys.argv[1]), list(m["examples"]()))
PY
python3 "$here/speed.py" "$base" "$next" "$work/timing" > "$out/timing.jsonl"
tail -1 "$out/timing.jsonl"
