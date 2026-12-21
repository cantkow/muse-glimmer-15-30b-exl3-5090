"""Unit tests for Muse-Glimmer-1.5-30B EXL3 RTX 5090 recipe configuration and command rendering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cuda import config, systemd, weights


class TestConfig(unittest.TestCase):
    def test_defaults_validate_cleanly(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={})
        self.assertEqual(config.validate(s), [])
        self.assertEqual(s.repo, "BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg")
        self.assertTrue(s.vision)
        self.assertEqual(s.context, 1048576)
        self.assertEqual(s.sm, 120)
        self.assertTrue(s.effective_drafts)
        self.assertEqual(s.drafter, "dflash2")
        self.assertEqual(s.drafter_repo, "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant")
        self.assertEqual(s.prompt_cache_gib, 24.0)
        self.assertIsNotNone(s.chat_template_path)
        self.assertTrue(s.chat_template_path.is_file())
        args = s.serve_args()
        self.assertIn("--vision", args)
        self.assertIn("--context", args)
        self.assertIn("1048576", args)
        self.assertIn("--drafter", args)
        self.assertIn("--chat-template", args)
        self.assertIn("--no-thinking", args)
        self.assertIn("--temperature", args)
        self.assertIn("0.3", args)
        self.assertNotIn("--no-drafts", args)

    def test_drafter_and_reference_modes(self) -> None:
        s_none = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "none"})
        self.assertEqual(config.validate(s_none), [])
        self.assertFalse(s_none.effective_drafts)
        self.assertIn("--no-drafts", s_none.serve_args())
        self.assertNotIn("--drafter", s_none.serve_args())

        s_ref = config.load(local_path=Path("/nonexistent/local.toml"), environ={"PROFILE": "reference"})
        self.assertEqual(config.validate(s_ref), [])
        self.assertFalse(s_ref.effective_drafts)
        self.assertIn("--no-drafts", s_ref.serve_args())

        s_bad = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "bogus"})
        self.assertTrue(any("serve.drafter" in p for p in config.validate(s_bad)))

    def test_stock_chat_template_opt_out(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={"CHAT_TEMPLATE": "", "THINKING": "true"})
        self.assertEqual(config.validate(s), [])
        self.assertIsNone(s.chat_template_path)
        args = s.serve_args()
        self.assertNotIn("--chat-template", args)
        self.assertIn("--thinking", args)

    def test_validation_rejects_bad_values(self) -> None:
        s = config.load(
            local_path=Path("/nonexistent/local.toml"),
            environ={"SM": "75", "CONTEXT": "2000000", "PROFILE": "invalid"},
        )
        problems = config.validate(s)
        self.assertTrue(any("engine.sm" in p for p in problems))
        self.assertTrue(any("serve.context" in p for p in problems))
        self.assertTrue(any("serve.profile" in p for p in problems))

    def test_lib_dir_wires_jpeg_and_webp_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ld = Path(td)
            (ld / "libturbojpeg.so.0").write_bytes(b"")
            (ld / "libwebpdecoder.so.3").write_bytes(b"")
            s = config.load(local_path=Path("/nonexistent/local.toml"), environ={"LIB_DIR": str(ld)})
            self.assertEqual(config.validate(s), [])
            env = s.serve_env()
            self.assertEqual(env["TENSORFOLD_LIBTURBOJPEG"], str(ld / "libturbojpeg.so.0"))
            self.assertEqual(env["TENSORFOLD_LIBWEBP"], str(ld / "libwebpdecoder.so.3"))

    def test_systemd_unit_renders(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={})
        unit = systemd.render(s, host="0.0.0.0", port=30000)
        self.assertIn("Environment=HOST=0.0.0.0", unit)
        self.assertIn("Environment=PORT=30000", unit)
        self.assertIn("-m cuda up --foreground --no-download", unit)

    def test_ensure_staged_accepts_complete_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hf_cache = root / "hf"
            rev = "a" * 40
            snap = hf_cache / "hub" / "models--org--muse" / "snapshots" / rev
            snap.mkdir(parents=True)
            for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
                (snap / name).write_text("{}", encoding="utf-8")
            s = config.load(
                local_path=Path("/nonexistent/local.toml"),
                environ={
                    "REPO": "org/muse",
                    "REVISION": rev,
                    "HF_CACHE": str(hf_cache),
                    "DRAFTER": "none",
                },
            )
            self.assertEqual(weights.ensure_staged(s, download=False), snap)


if __name__ == "__main__":
    unittest.main()
