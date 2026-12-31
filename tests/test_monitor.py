"""Offline tests. All model bytes and API responses here are synthetic."""

import copy
import gzip
import hashlib
import io
import json
import sys
import tarfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import monitor as m


OLD = b"synthetic version 1"
NEW = b"synthetic version 2"
REVISION = "2" * 40
URL = f"https://huggingface.co/example/asr/resolve/{REVISION}/model.gz"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive(entries):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:bz2") as out:
        for path, data in entries:
            info = tarfile.TarInfo(path)
            info.size = len(data)
            out.addfile(info, io.BytesIO(data))
    return stream.getvalue()


def source(name="tinyasr-ru-it"):
    return {
        "id": name, "repo": "example/asr", "revision": "1" * 40,
        "path": "model.gz", "format": "gzip", "file": "model",
        "source_sha256": digest(gzip.compress(OLD, mtime=1)), "sha256": digest(OLD),
    }


class ModelChanges(unittest.TestCase):
    def test_new_commit_alone_is_not_an_update(self):
        state, _ = m.classify(source(), REVISION, URL, gzip.compress(OLD, mtime=1))
        self.assertEqual(state, "unchanged")

    def test_gzip_metadata_only_is_repacked(self):
        data = gzip.compress(OLD, mtime=2)
        state, record = m.classify(source(), REVISION, URL, data)
        self.assertEqual(state, "repacked")
        self.assertEqual(record["sha256"], digest(OLD))
        self.assertEqual(record["source_sha256"], digest(data))

    def test_new_weights_report_revision_and_both_hashes(self):
        item = source()
        data = gzip.compress(NEW, mtime=1)
        state, record = m.classify(item, REVISION, URL, data)
        self.assertEqual(state, "candidates")
        expected = {
            "id": item["id"], "kind": "weights", "repo": item["repo"],
            "path": item["path"], "revision": REVISION, "url": URL,
            "pinned_sha256": digest(OLD), "sha256": digest(NEW),
            "source_sha256": digest(data),
        }
        for key, value in expected.items():
            self.assertEqual(record[key], value, key)

    def test_checkpoint_compares_against_pt_not_exported_onnx(self):
        item = dict(source("redimnet2-b2"), format="raw", kind="checkpoint",
                    file="model.onnx", path="model.pt", source_sha256=digest(OLD),
                    sha256=digest(b"locally exported ONNX"))
        url = "https://github.com/example/redim/releases/download/v2/model.pt"
        self.assertEqual(m.classify(item, "v2", url, OLD)[0], "unchanged")
        state, record = m.classify(item, "v2", url, NEW)
        self.assertEqual(state, "candidates")
        self.assertEqual(record["kind"], "checkpoint")
        self.assertEqual(record["source_sha256"], digest(NEW))

    def test_failed_source_does_not_hide_an_update_or_mutate_pins(self):
        items = [source(name) for name in ("offline", "invalid", "changed", "same", "rewrapped")]
        before = copy.deepcopy(items)

        def fake_fetch(item):
            name = item["id"]
            if name == "offline":
                raise OSError("timeout")
            if name == "invalid":
                raise ValueError("missing release asset")
            data = NEW if name == "changed" else OLD
            return REVISION, URL, gzip.compress(data, mtime=2 if name == "rewrapped" else 1)

        report = json.loads(json.dumps(m.scan(items, fake_fetch)))
        self.assertEqual(items, before)
        self.assertEqual(report["schema"], 1)
        self.assertEqual({r["id"] for r in report["errors"]}, {"offline", "invalid"})
        self.assertEqual([r["id"] for r in report["candidates"]], ["changed"])
        self.assertEqual([r["id"] for r in report["repacked"]], ["rewrapped"])
        self.assertEqual(len(report["unchanged"]), 1)


class InputChecks(unittest.TestCase):
    def test_tar_requires_the_exact_model_path(self):
        item = {"format": "tar.bz2", "member": "segment/model.onnx"}
        data = archive([("other/model.onnx", NEW), ("segment/model.onnx", OLD)])
        self.assertEqual(m.unpack(data, item), OLD)
        with self.assertRaises(ValueError):
            m.unpack(archive([("other/model.onnx", NEW)]), item)

    @patch.object(m, "MAX_BYTES", 4096)
    def test_input_and_decompressed_output_are_bounded(self):
        large = b"x" * 4097
        for item, data in [
            ({"format": "raw"}, large),
            ({"format": "gzip"}, gzip.compress(large)),
            ({"format": "tar.bz2", "member": "weights"}, archive([("weights", large)])),
        ]:
            with self.subTest(format=item["format"]), self.assertRaises(ValueError):
                m.unpack(data, item)

    def test_only_https_on_trusted_hosts_without_credentials(self):
        for url in (URL, "https://api.github.com/repos/example/asr/releases/latest"):
            m.check_url(url)
        for url in (
            "http://huggingface.co/example/asr", "https://user@api.github.com/",
            "https://huggingface.co@elsewhere.example/", "https://localhost/",
            "https://127.0.0.1/", "https://[::1]/", "https://api.github.com.example/",
            "file:///tmp/weights",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                m.check_url(url)


class Providers(unittest.TestCase):
    def setUp(self):
        self.items = {s["id"]: s for s in json.loads((ROOT / "sources.json").read_text())["sources"]}

    def test_pins(self):
        self.assertEqual(len(self.items), 8)
        for item in self.items.values():
            for field in ("sha256", "source_sha256"):
                self.assertRegex(item[field], r"^[0-9a-f]{64}$")
            if item["provider"] != "github-release":
                self.assertRegex(item["revision"], r"^[0-9a-f]{40}$")

    @patch.object(m, "download")
    def test_hf_lfs_candidate_uses_exact_revision_and_checks_license(self, download):
        item = dict(self.items["tinyasr-ru-it"], license_sha256=digest(b"LICENSE"))
        payload = gzip.compress(NEW)
        meta = {"sha": REVISION, "siblings": [{"rfilename": item["path"], "lfs": {
            "sha256": digest(payload), "size": len(payload)}}]}
        download.side_effect = [json.dumps(meta).encode(), b"LICENSE", payload]
        report = m.scan([item])
        self.assertFalse(report["errors"])
        row, = report["candidates"]
        self.assertIn(f"/resolve/{REVISION}/", row["url"])
        self.assertEqual(row["sha256"], digest(NEW))
        self.assertFalse(row["license_changed"])
        self.assertEqual([call.args[0] for call in download.call_args_list[1:]],
                         [row["license_url"], row["url"]])

    @patch.object(m, "download")
    def test_hf_same_lfs_hash_skips_model_but_surfaces_changed_license(self, download):
        item = self.items["nemotron"]
        meta = {"sha": REVISION, "siblings": [{"rfilename": item["path"], "lfs": {
            "sha256": item["source_sha256"], "size": 106179488}}]}
        download.side_effect = [json.dumps(meta).encode(), b"changed license"]
        report = m.scan([item])
        self.assertEqual(download.call_count, 2)
        self.assertTrue(report["errors"])
        self.assertTrue(report["unchanged"][0]["license_changed"])

    @patch.object(m, "download")
    def test_github_follows_lfs_and_rejects_mismatched_hash(self, download):
        item = self.items["silero-vad"]
        payload = gzip.compress(NEW)
        pointer = (f"version https://git-lfs.github.com/spec/v1\n"
                   f"oid sha256:{digest(payload)}\nsize {len(payload)}\n").encode()
        response = [json.dumps([{"sha": REVISION}]).encode(), pointer]
        download.side_effect = [*response, payload, *response, bytes(len(payload))]
        row, = m.scan([item])["candidates"]
        self.assertEqual(row["sha256"], digest(NEW))
        self.assertIn("media.githubusercontent.com/media/", row["url"])
        self.assertIn(REVISION, row["url"])
        self.assertIn("digest mismatch", m.scan([item])["errors"][0]["error"])

    @patch.object(m, "download")
    def test_release_resolves_tag_and_specific_asset(self, download):
        for name in ("redimnet2", "wespeaker"):
            item = self.items[name]
            tag = item.get("watch_tag", "v2.0.0")
            url = f'https://github.com/{item["repo"]}/releases/download/{tag}/{item["path"]}'
            release = {"tag_name": tag, "assets": [{"name": "unrelated.onnx"}, {
                "name": item["path"], "id": 123, "state": "uploaded", "size": len(NEW),
                "browser_download_url": url, "digest": "sha256:" + digest(NEW)}]}
            download.side_effect = [json.dumps(release).encode(), NEW]
            candidate, = m.scan([item])["candidates"]
            self.assertEqual(candidate["asset_id"], 123)
            self.assertEqual(candidate["revision"], tag)
            query = download.call_args_list[-2].args[0]
            self.assertTrue(query.endswith("/releases/latest" if name == "redimnet2"
                                           else "/releases/tags/speaker-recongition-models"))

    @patch.object(m, "download")
    def test_invalid_metadata_isolated_and_never_accepted_as_changed_weights(self, download):
        download.side_effect = [b'{"sha":"main","siblings":[]}', b'null', b'[]']
        report = m.scan([self.items[x] for x in ("tinyasr-ru-it", "wespeaker", "tinylid")])
        self.assertEqual(len(report["errors"]), 3)
        self.assertFalse(report["candidates"])


if __name__ == "__main__":
    unittest.main()
