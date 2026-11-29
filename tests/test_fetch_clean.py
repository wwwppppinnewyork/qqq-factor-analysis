import importlib.util
import io
import shutil
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_NAME = "qqq_spy_ff_monthly_crisis.csv"
PRICES = "qqq_spy_adjclose_monthly.csv"
INDUSTRY = "ff_industry10_hitec_vw.csv"


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        resources = ExitStack()
        self.addCleanup(resources.close)
        resources.enter_context(redirect_stdout(io.StringIO()))
        self.root = Path(resources.enter_context(tempfile.TemporaryDirectory()))
        project = self.root / "project"
        self.frozen = project / "qqq_dataset"
        self.raw = self.frozen / "raw_qqq"
        shutil.copytree(ROOT / "qqq_dataset" / "raw_qqq", self.raw)
        shutil.copy2(ROOT / "qqq_dataset" / DATA_NAME, self.frozen / DATA_NAME)
        script = project / "code" / "01_fetch_clean.py"
        script.parent.mkdir()
        shutil.copy2(ROOT / "code" / script.name, script)
        spec = importlib.util.spec_from_file_location("fetch_clean", script)
        self.pipeline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.pipeline)
        self.destination = self.root / "snapshots" / "new"
        self.destination.parent.mkdir()

    def frozen_contents(self):
        return {p.relative_to(self.frozen): p.read_bytes()
                for p in self.frozen.rglob("*") if p.is_file()}

    def supply_raw(self, raw):
        # Mirror a normal download with the original factor history. The unused
        # pre-sample momentum values stand in for values absent from the bundle.
        raw.mkdir(parents=True, exist_ok=True)
        ff5 = self.pipeline.read_french_monthly(next(self.raw.glob("*.zip")).read_bytes())
        momentum = pd.concat([pd.read_csv(p, dtype={"ym": str})
                              for p in sorted(self.raw.glob("ff5_mom_*.csv"))])
        ff5["Mom"] = momentum.set_index("ym")["Mom"].reindex(ff5.index).fillna(0)
        ff5.to_csv(raw / "ff5_mom_full.csv")
        shutil.copy2(self.raw / INDUSTRY, raw / INDUSTRY)
        shutil.copy2(self.raw / PRICES, raw / PRICES)

    def test_default_and_offline_rebuild_the_reference_without_downloading(self):
        reference = self.frozen_contents()
        with patch.object(self.pipeline, "fetch") as download:
            for args in ([], ["--offline"]):
                with self.subTest(args=args):
                    (self.frozen / DATA_NAME).unlink()
                    self.pipeline.main(args)
                    self.assertEqual(self.frozen_contents(), reference)
            download.assert_not_called()

    def test_successful_refresh_publishes_both_raw_data_and_clean_output(self):
        reference = self.frozen_contents()
        with patch.object(self.pipeline, "fetch", side_effect=self.supply_raw):
            self.pipeline.main(["--refresh", str(self.destination)])
        new_raw = self.destination / "raw_qqq"
        for name in ("ff5_mom_full.csv", INDUSTRY, PRICES):
            self.assertTrue((new_raw / name).is_file(), name)
        pd.testing.assert_frame_equal(pd.read_csv(self.destination / DATA_NAME),
                                      pd.read_csv(self.frozen / DATA_NAME))
        self.assertEqual(self.frozen_contents(), reference)

    def test_failed_provider_does_not_publish_partial_inputs(self):
        reference = self.frozen_contents()

        def interrupted_download(raw):
            raw.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.raw / INDUSTRY, raw / INDUSTRY)
            raise OSError("connection interrupted")

        with patch.object(self.pipeline, "fetch", side_effect=interrupted_download):
            with self.assertRaises(OSError):
                self.pipeline.main(["--refresh", str(self.destination)])
        self.assertEqual(list(self.destination.parent.iterdir()), [])
        self.assertEqual(self.frozen_contents(), reference)

    def test_incomplete_or_shortened_price_series_cannot_replace_the_sample(self):
        reference = self.frozen_contents()
        for problem in ("missing SPY", "truncated history"):
            with self.subTest(problem=problem):
                def incomplete_download(raw):
                    self.supply_raw(raw)
                    prices = pd.read_csv(raw / PRICES)
                    if problem == "missing SPY":
                        prices["SPY"] = float("nan")
                    else:
                        prices = prices.loc[prices["ym"] < 202410]
                    prices.to_csv(raw / PRICES, index=False)

                with patch.object(self.pipeline, "fetch", side_effect=incomplete_download):
                    with self.assertRaises(ValueError):
                        self.pipeline.main(["--refresh", str(self.destination)])
                self.assertEqual(list(self.destination.parent.iterdir()), [])
                self.assertEqual(self.frozen_contents(), reference)

    def test_existing_snapshot_survives_a_second_refresh(self):
        self.destination.mkdir()
        marker = self.destination / "original.csv"
        marker.write_text("preserved")
        with patch.object(self.pipeline, "fetch") as download:
            with self.assertRaises(FileExistsError):
                self.pipeline.main(["--refresh", str(self.destination)])
            download.assert_not_called()
        self.assertEqual(marker.read_text(), "preserved")


if __name__ == "__main__":
    unittest.main()
