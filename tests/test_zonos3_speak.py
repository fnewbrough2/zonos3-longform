import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_PATH = os.path.join(REPO_ROOT, "bin", "zonos3-speak")


def load_module():
    loader = importlib.machinery.SourceFileLoader("zonos3_speak", SCRIPT_PATH)
    spec = importlib.util.spec_from_loader("zonos3_speak", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


zs = load_module()


class TestChunking(unittest.TestCase):
    def test_short_text_stays_single_chunk(self):
        text = "Hello world. This is a short two-sentence utterance."
        chunks = zs.split_chunks(text, limit=100)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], text)

    def test_long_text_splits_on_sentence_boundaries(self):
        sentences = [
            f"Sentence number {i} contains enough words to test clean boundary splitting."
            for i in range(1, 20)
        ]
        text = " ".join(sentences)
        self.assertGreater(zs.count_words(text), 100)
        chunks = zs.split_chunks(text, limit=60)
        self.assertGreater(len(chunks), 1)
        for ch in chunks:
            self.assertLessEqual(zs.count_words(ch), 60)
            self.assertTrue(ch.endswith("."))

    def test_paragraph_breaks_preserved_in_splitting(self):
        p1 = " ".join(["Alpha beta gamma delta epsilon."] * 8)
        p2 = " ".join(["Zeta eta theta iota kappa."] * 8)
        chunks = zs.split_chunks(f"{p1}\n\n{p2}", limit=45)
        self.assertGreaterEqual(len(chunks), 2)
        for ch in chunks:
            self.assertLessEqual(zs.count_words(ch), 45)

    def test_oversized_single_sentence_falls_back_cleanly(self):
        clauses = ", ".join(f"clause {i} has several words here" for i in range(1, 25))
        chunks = zs.split_chunks(clauses, limit=30)
        self.assertGreater(len(chunks), 1)
        for ch in chunks:
            self.assertLessEqual(zs.count_words(ch), 30)

        no_punct = " ".join(f"word{i}" for i in range(75))
        chunks2 = zs.split_chunks(no_punct, limit=25)
        self.assertEqual(len(chunks2), 3)
        for ch in chunks2:
            self.assertLessEqual(zs.count_words(ch), 25)

    def test_decimals_and_abbreviations_not_mangled(self):
        text = (
            "Dr. Smith measured 12.5 frames per second in the U.S.A. "
            "at 9 a.m. for $1.2M. Next sentence."
        )
        sents = zs.split_sentences(text)
        self.assertEqual(
            sents,
            [
                "Dr. Smith measured 12.5 frames per second in the U.S.A. at 9 a.m. for $1.2M.",
                "Next sentence.",
            ],
        )
        chunks = zs.split_chunks(text, limit=8)
        rejoined = " ".join(chunks)
        for token in ("Dr. Smith", "12.5", "U.S.A.", "a.m.", "$1.2M."):
            self.assertIn(token, rejoined)
        for mangled in ("12. 5", "U. S. A.", "a. m.", "$1. 2M"):
            self.assertNotIn(mangled, rejoined)


class TestDynamicMaxFrames(unittest.TestCase):
    def test_floor_is_300(self):
        self.assertEqual(zs.calc_max_frames("Hello.", wpm=140, safe_max_frames=1800), 300)

    def test_ceiling_respects_safe_max_frames(self):
        huge = " ".join(["word"] * 400)
        self.assertEqual(zs.calc_max_frames(huge, wpm=140, safe_max_frames=1800), 1800)
        self.assertEqual(zs.calc_max_frames(huge, wpm=140, safe_max_frames=900), 900)

    def test_scales_with_words_and_wpm(self):
        text_75 = " ".join(["word"] * 75)
        self.assertEqual(zs.calc_max_frames(text_75, wpm=140, safe_max_frames=1800), 862)
        slow = zs.calc_max_frames(text_75, wpm=100, safe_max_frames=1800)
        fast = zs.calc_max_frames(text_75, wpm=180, safe_max_frames=1800)
        self.assertGreater(slow, 862)
        self.assertLess(fast, 862)


class TestEosParser(unittest.TestCase):
    def test_parse_normal_eos(self):
        log = "loading model...\ntts: 492 frames, eos_frame=492\nwrote out.wav\n"
        self.assertEqual(zs.parse_eos_log(log), (492, 492))

    def test_parse_truncated_eos(self):
        log = "tts: 450 frames, eos_frame=-1\n"
        self.assertEqual(zs.parse_eos_log(log), (450, -1))

    def test_parse_missing_eos(self):
        self.assertEqual(zs.parse_eos_log("unrelated output"), (-1, -1))


class TestRecoveryLogic(unittest.TestCase):
    def test_retry_with_bumped_max_recovers(self):
        calls = []

        def fake_runner(chunk, wav_path, log_path, max_frames):
            calls.append((chunk, max_frames))
            with open(wav_path, "wb") as f:
                f.write(b"RIFF0000")
            if len(calls) == 1:
                return (0, max_frames, -1)
            return (0, max_frames - 20, max_frames - 20)

        with tempfile.TemporaryDirectory() as tmp:
            wavs = zs.render_chunks_with_recovery(
                ["This is a moderately sized sentence for retry testing."],
                tmp,
                fake_runner,
                wpm=140,
                safe_max_frames=1800,
            )
            self.assertIsNotNone(wavs)
            self.assertEqual(len(wavs), 1)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][1], 300)
            self.assertEqual(calls[1][1], 450)

    def test_persistent_truncation_splits_in_half(self):
        calls = []

        def fake_runner(chunk, wav_path, log_path, max_frames):
            calls.append((zs.count_words(chunk), max_frames))
            with open(wav_path, "wb") as f:
                f.write(b"RIFF0000")
            if zs.count_words(chunk) > 10:
                return (0, max_frames, -1)
            return (0, 120, 120)

        chunk = " ".join(f"word{i}" for i in range(16))
        with tempfile.TemporaryDirectory() as tmp:
            wavs = zs.render_chunks_with_recovery(
                [chunk],
                tmp,
                fake_runner,
                wpm=140,
                safe_max_frames=1800,
            )
            self.assertIsNotNone(wavs)
            self.assertEqual(len(wavs), 2)
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[2][0], 8)
            self.assertEqual(calls[3][0], 8)

    def test_unrecoverable_truncation_returns_none(self):
        def always_truncated(chunk, wav_path, log_path, max_frames):
            with open(wav_path, "wb") as f:
                f.write(b"RIFF0000")
            return (0, max_frames, -1)

        with tempfile.TemporaryDirectory() as tmp:
            wavs = zs.render_chunks_with_recovery(
                ["Short five word test here."],
                tmp,
                always_truncated,
                wpm=140,
                safe_max_frames=1800,
            )
            self.assertIsNone(wavs)


class TestEnvValidationAndResolution(unittest.TestCase):
    def test_empty_env_does_not_crash_help(self):
        env = os.environ.copy()
        env["ZONOS3_WPM"] = ""
        env["ZONOS3_SEED"] = "   "
        proc = subprocess.run(
            [sys.executable, SCRIPT_PATH, "--help"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("usage: zonos3-speak", proc.stdout)

    def test_malformed_env_exits_2_without_breaking_help(self):
        env = os.environ.copy()
        env["ZONOS3_WPM"] = "not-a-number"
        help_proc = subprocess.run(
            [sys.executable, SCRIPT_PATH, "--help"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(help_proc.returncode, 0)

        run_proc = subprocess.run(
            [sys.executable, SCRIPT_PATH, "--dry-run", "--text", "Hello."],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(run_proc.returncode, 2)
        self.assertIn("ZONOS3_WPM", run_proc.stderr)

    def test_numeric_bounds_validation(self):
        invalid_cases = [
            ["--wpm", "0"],
            ["--wpm", "-10"],
            ["--max-chunk-words", "0"],
            ["--safe-max-frames", "0"],
            ["--pause-ms", "-1"],
            ["--lock-timeout", "-5"],
        ]
        for extra in invalid_cases:
            with self.subTest(args=extra):
                proc = subprocess.run(
                    [sys.executable, SCRIPT_PATH, "--dry-run", "--text", "Hello.", *extra],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 2)
                self.assertIn("error:", proc.stderr)

    def test_symlinked_zonos_bin_resolves_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            real_build = os.path.join(tmp, "repo", "build")
            real_gguf = os.path.join(tmp, "repo", "gguf")
            link_dir = os.path.join(tmp, "local_bin")
            os.makedirs(real_build)
            os.makedirs(real_gguf)
            os.makedirs(link_dir)

            real_cli = os.path.join(real_build, "zonos3-cli")
            model_file = os.path.join(real_gguf, "backbone-ptq.gguf")
            link_cli = os.path.join(link_dir, "zonos3-cli")

            with open(real_cli, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\n")
            os.chmod(real_cli, 0o755)
            with open(model_file, "wb") as f:
                f.write(b"GGUF")
            os.symlink(real_cli, link_cli)

            resolved = zs.resolve_model_path(None, link_cli)
            self.assertEqual(resolved, os.path.realpath(model_file))

    def test_missing_flock_exits_2_with_friendly_message(self):
        with mock.patch.object(zs.shutil, "which", side_effect=lambda name: None if name == "flock" else "/bin/true"):
            rc = zs.main(["--text", "Hello.", "--out", "/tmp/unused.mp3"])
            self.assertEqual(rc, 2)


class TestDryRunCLI(unittest.TestCase):
    def test_dry_run_json_output(self):
        text = " ".join(
            f"Sentence {i} verifies dry run planning and frame budgeting." for i in range(1, 18)
        )
        proc = subprocess.run(
            [
                sys.executable,
                SCRIPT_PATH,
                "--text",
                text,
                "--max-chunk-words",
                "60",
                "--wpm",
                "140",
                "--dry-run",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertGreater(data["chunk_count"], 1)
        self.assertEqual(data["wpm"], 140.0)
        self.assertEqual(data["safe_max_frames"], 1800)
        for ch in data["chunks"]:
            self.assertLessEqual(ch["words"], 60)
            self.assertGreaterEqual(ch["max_frames"], 300)
            self.assertLessEqual(ch["max_frames"], 1800)

    def test_dry_run_stdin(self):
        proc = subprocess.run(
            [sys.executable, SCRIPT_PATH, "--text-file", "-", "--dry-run"],
            input="Hello from standard input.",
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Plan: 1 chunk(s)", proc.stdout)
        self.assertIn("--max=300", proc.stdout)


if __name__ == "__main__":
    unittest.main()
