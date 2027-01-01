import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bundle import check_pins


class CatalogTests(unittest.TestCase):
    def test_asset_contract(self):
        pins = json.loads(Path("sources.json").read_text())["sources"]
        approved = json.loads(Path("catalog.json").read_text())
        check_pins(approved, pins)
        for key, value in [("name", "../unsafe"), ("size", -1), ("sha256", "0" * 64)]:
            changed = copy.deepcopy(approved)
            changed["files"][0][key] = value
            with self.assertRaises(ValueError):
                check_pins(changed, pins)
        for key, value in [("api", 11), ("version", 1), ("files", approved["files"][:-1])]:
            with self.assertRaises(ValueError):
                check_pins({**approved, key: value}, pins)
