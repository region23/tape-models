"""Offline tests. No real model, network connection or release credentials."""

import gzip
import hashlib
import io
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from scripts import release


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class PrepareTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.sources = root / "sources.json"
        self.out = root / "dist"
        self.archive = root / "model.tzf.gz"
        self.license = root / "LICENSE"
        self.model = b"TZF3" + b"synthetic " * 100
        self.archive.write_bytes(gzip.compress(self.model, mtime=0))
        self.license.write_bytes(b"synthetic license\n")
        self.pin = {
            "id": "tinyasr-ru-it",
            **release.ORIGIN,
            "revision": "a" * 40,
            "source_sha256": sha256(self.archive.read_bytes()),
            "sha256": sha256(self.model),
            "license_sha256": sha256(self.license.read_bytes()),
        }
        self.registry = {"schema": 1, "sources": [self.pin]}
        network = patch("urllib.request.build_opener", side_effect=AssertionError("network"))
        self.network = network.start()
        self.addCleanup(network.stop)

    def prepare(self):
        self.sources.write_text(json.dumps(self.registry))
        return release.prepare(self.sources, self.out, self.pin["id"], self.archive, self.license)

    def test_assets_and_checksums(self):
        self.out.mkdir()
        tag = self.prepare()
        self.assertEqual(tag, "tinyasr-ru-it-" + sha256(self.model)[:12])
        catalog = json.loads((self.out / "models.json").read_bytes())
        self.assertEqual((catalog["schema"], catalog["tag"]), (1, tag))
        model, = catalog["models"]
        for key, value in self.pin.items():
            self.assertEqual(model[key], value)
        self.assertEqual(model["size"], len(self.model))
        self.assertEqual(model["source_size"], self.archive.stat().st_size)
        self.assertEqual(model["license_size"], self.license.stat().st_size)
        self.assertTrue(model["url"].endswith(f"/{tag}/en-ru-uk.tzf.gz"))
        self.assertTrue(model["license_url"].endswith(f"/{tag}/TinyASR-RU-IT-LICENSE"))
        self.assertEqual((self.out / model["path"]).read_bytes(), self.archive.read_bytes())
        self.assertEqual((self.out / model["license_file"]).read_bytes(), self.license.read_bytes())
        files = {"en-ru-uk.tzf.gz", "TinyASR-RU-IT-LICENSE", "models.json"}
        self.assertEqual({p.name for p in self.out.iterdir()}, files | {"SHA256SUMS"})
        expected = [f"{sha256((self.out / name).read_bytes())}  {name}" for name in sorted(files)]
        self.assertEqual((self.out / "SHA256SUMS").read_text().splitlines(), expected)

    def test_mock_download_uses_full_revision_for_both_files(self):
        self.sources.write_text(json.dumps(self.registry))
        self.network.side_effect = None
        fetch = self.network.return_value.open
        fetch.side_effect = [io.BytesIO(p.read_bytes()) for p in (self.license, self.archive)]
        release.prepare(self.sources, self.out, self.pin["id"])
        base = "https://huggingface.co/alesha-pro/TinyASR-RU-IT/resolve/" + "a" * 40
        self.assertEqual([call.args[0] for call in fetch.call_args_list],
                         [base + "/LICENSE", base + "/en-ru-uk.tzf.gz"])

    def test_redirect_must_stay_on_secure_hub_hosts(self):
        request = urllib.request.Request("https://huggingface.co/model")
        redirect = release.HubRedirects().redirect_request
        for bad in ("http://huggingface.co/file", "https://fakehuggingface.co/file",
                    "https://hf.co.example.com/file", "https://user@huggingface.co/file"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redirect(request, None, 302, "", {}, bad)
        cdn = "https://cas-bridge.xethub.hf.co/file"
        self.assertEqual(redirect(request, None, 302, "", {}, cdn).full_url, cdn)

    def test_rejects_unreviewed_layout_and_unpinned_sources(self):
        for key, bad in [
            ("id", "nemotron"), ("repo", "other/repo"), ("provider", "github"),
            ("revision", "main"), ("revision", "a" * 7), ("path", "../x"),
            ("file", "../x"), ("format", "raw"), ("license_path", "README.md"),
            ("sha256", None), ("source_sha256", "z" * 64), ("license_sha256", ""),
        ]:
            with self.subTest(key=key), patch.dict(self.pin, {key: bad}):
                with self.assertRaises(ValueError):
                    self.prepare()
                self.assertFalse(self.out.exists())

    def test_rejects_ambiguous_registry(self):
        self.registry["sources"].append(self.pin)
        with self.assertRaises(ValueError):
            self.prepare()
        self.sources.write_text('{"schema": 1, "schema": 1, "sources": []}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            release.read_pin(self.sources, self.pin["id"])

    def test_no_partial_output_on_any_digest_mismatch(self):
        for key in ("source_sha256", "license_sha256", "sha256"):
            with self.subTest(key=key), patch.dict(self.pin, {key: "0" * 64}):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    self.prepare()
                self.assertFalse(self.out.exists())

    def test_corrupt_gzip_and_wrong_model_type(self):
        for data in (self.archive.read_bytes()[:-3], gzip.compress(b"not a TZF3")):
            self.archive.write_bytes(data)
            self.pin["source_sha256"] = sha256(data)
            with self.assertRaises((ValueError, EOFError, gzip.BadGzipFile)):
                self.prepare()
            self.assertFalse(self.out.exists())

    def test_expanded_size_limit(self):
        with patch.object(release, "MODEL_LIMIT", len(self.model) - 1):
            with self.assertRaisesRegex(ValueError, "en-ru-uk.tzf exceeds"):
                self.prepare()
        self.assertFalse(self.out.exists())

    def test_incomplete_offline_inputs_never_fetch_from_hub(self):
        with self.assertRaisesRegex(ValueError, "offline mode"):
            release.prepare(self.sources, self.out, self.pin["id"], self.archive)

    def test_does_not_replace_an_existing_release(self):
        self.prepare()
        previous = (self.out / "models.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "empty directory"):
            self.prepare()
        self.assertEqual((self.out / "models.json").read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
