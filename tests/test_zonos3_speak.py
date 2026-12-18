import importlib.machinery
import importlib.util
import contextlib
import io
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


class TestPronunciationLexicon(unittest.TestCase):
    def test_builtin_tech_lexicon_exists_and_normalizes(self):
        bp = zs.builtin_tech_lexicon_path()
        self.assertTrue(os.path.isfile(bp))
        cs, ci, norm_nums = zs.load_lexicons([bp], engine="zonos3")
        self.assertTrue(norm_nums)

        sample = (
            "Our Kubernetes APIs run PostgreSQL, SQL, NoSQL, gRPC, and CI/CD "
            "on AWS with nginx and kubectl for TCO, ROI, EBITDA, and KPIs."
        )
        out = zs.apply_lexicon(sample, cs, ci, normalize_numbers=True)
        for expected in (
            "Koo-ber-net-eez",
            "A-P-Is",
            "Post-gres-Q-L",
            "sequel",
            "no sequel",
            "G-R-P-C",
            "C-I C-D",
            "A-W-S",
            "engine-X",
            "kube-control",
            "T-C-O",
            "R-O-I",
            "ee-bit-dah",
            "K-P-Is",
        ):
            self.assertIn(expected, out)

    def test_case_sensitivity_and_no_false_positives(self):
        bp = zs.builtin_tech_lexicon_path()
        cs, ci, _ = zs.load_lexicons([bp], engine="zonos3")
        normal_english = (
            "She said her arms rested on the table near the urban apiary, "
            "while ai, ui, ux, bi, ml, vp, fy, tb, and rest stayed lowercase."
        )
        out = zs.apply_lexicon(normal_english, cs, ci, normalize_numbers=True)
        self.assertEqual(out, normal_english)

    def test_two_letter_acronyms_not_hyphenated(self):
        bp = zs.builtin_tech_lexicon_path()
        cs, ci, _ = zs.load_lexicons([bp], engine="zonos3")
        sample = "Our AI platform helps the VP review BI, ML, UI, and UX."
        out = zs.apply_lexicon(sample, cs, ci, normalize_numbers=True)
        self.assertEqual(out, sample)
        for bad in ("A-I", "B-I", "M-L", "U-I", "U-X", "V-P"):
            self.assertNotIn(bad, out)

    def test_currency_units_and_fiscal_years(self):
        text = (
            "We run 24/7 with $1.2M ARR, $500K OpEx, $2.5B TAM in FY26 Q3, "
            "3.5x faster at 150ms, 44.1 kHz, 10Gbps, 100Mbps, 2 TB, and 15 fps."
        )
        out = zs.normalize_numbers_and_units(text)
        for expected in (
            "twenty-four seven",
            "1.2 million dollars",
            "500 thousand dollars",
            "2.5 billion dollars",
            "fiscal year twenty-six",
            "Q 3",
            "3.5 times",
            "150 milliseconds",
            "44.1 kilohertz",
            "10 gigabits per second",
            "100 megabits per second",
            "2 terabytes",
            "15 frames per second",
        ):
            self.assertIn(expected, out)

    def test_cli_builtin_lexicon_override_and_no_number_norm(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_path = os.path.join(tmp, "custom.json")
            with open(custom_path, "w", encoding="utf-8") as fh:
                json.dump({"case_sensitive": {"SQL": "S-Q-L"}}, fh)

            proc = subprocess.run(
                [
                    sys.executable,
                    SCRIPT_PATH,
                    "--builtin-tech-lexicon",
                    "--lexicon",
                    custom_path,
                    "--no-number-norm",
                    "--text",
                    "SQL costs $1.2M on Kubernetes.",
                    "--dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout)
            chunk_text = data["chunks"][0]["text"]
            self.assertIn("S-Q-L", chunk_text)
            self.assertIn("Koo-ber-net-eez", chunk_text)
            self.assertIn("$1.2M", chunk_text)


class TestStylesAndConditioning(unittest.TestCase):
    def test_style_presets_and_explicit_override(self):
        parser = zs.build_arg_parser()

        conv = zs.resolve_and_validate_options(parser.parse_args(["--style", "conversational"]))
        self.assertEqual(conv["style"], "conversational")
        self.assertEqual(conv["cfg_scale"], 1.5)
        self.assertEqual(conv["speaking_rate"], 13.5)
        self.assertEqual(conv["soft_band"], (0.85, 1.20))

        expr = zs.resolve_and_validate_options(parser.parse_args(["--style", "expressive"]))
        self.assertEqual(expr["style"], "expressive")
        self.assertEqual(expr["cfg_scale"], 1.3)
        self.assertEqual(expr["speaking_rate"], 11.5)
        self.assertEqual(expr["soft_band"], (0.75, 1.30))

        override = zs.resolve_and_validate_options(
            parser.parse_args(["--style", "expressive", "--cfg-scale", "1.8", "--speaking-rate", "12.0"])
        )
        self.assertEqual(override["cfg_scale"], 1.8)
        self.assertEqual(override["speaking_rate"], 12.0)

    def test_soft_band_pacing(self):
        # 14 words at 140 WPM -> target = 6.0s
        text = " ".join(f"word{i}" for i in range(14))
        # Rigid mode always nudges 6.6s (ratio 1.1) to 1.1
        self.assertAlmostEqual(zs.calc_tempo(text, 6.6, wpm=140.0, soft_band=None), 1.1, places=4)
        # Soft band [0.85, 1.20] leaves 6.6s (ratio 1.1) untouched at 1.0
        self.assertEqual(zs.calc_tempo(text, 6.6, wpm=140.0, soft_band=(0.85, 1.20)), 1.0)
        # Soft band leaves 5.4s (ratio 0.9) untouched at 1.0
        self.assertEqual(zs.calc_tempo(text, 5.4, wpm=140.0, soft_band=(0.85, 1.20)), 1.0)
        # Soft band gently nudges 8.4s (ratio 1.4 -> 1.4 / 1.20 = 1.1667)
        self.assertAlmostEqual(
            zs.calc_tempo(text, 8.4, wpm=140.0, soft_band=(0.85, 1.20)),
            1.4 / 1.20,
            places=4,
        )

    def test_verified_cli_conditioning_flags(self):
        cmd = zs.build_cli_command(
            zonos_bin="/bin/zonos3-cli",
            model_path="/models/backbone-ptq.gguf",
            chunk="Hello.",
            wav_path="/tmp/out.wav",
            embedding_path="/tmp/emb.npy",
            max_frames=300,
            speaking_rate=11.5,
            cfg_scale=1.3,
            loudness=-18.0,
            fmax=22050.0,
            silence_prefill=2,
            headroom_db=3.0,
            lock_file=None,
        )
        self.assertIn("--loudness", cmd)
        self.assertIn("-18", cmd)
        self.assertIn("--fmax", cmd)
        self.assertIn("22050", cmd)
        self.assertIn("--silence-prefill", cmd)
        self.assertIn("2", cmd)
        self.assertIn("--headroom-db", cmd)
        self.assertIn("3", cmd)

    def test_headroom_bounds_validation(self):
        proc = subprocess.run(
            [sys.executable, SCRIPT_PATH, "--dry-run", "--text", "Hello.", "--headroom-db", "25"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--headroom-db", proc.stderr)



class TestSteeringControls(unittest.TestCase):
    def test_validate_controls_and_spans(self) -> None:
        self.assertEqual(
            zs.validate_controls(["delivery.conversational=1.5", "emotions.happy=2.0"]),
            ["delivery.conversational=1.5", "emotions.happy=2"],
        )
        self.assertEqual(
            zs.validate_control_spans(["0:12:emphasis_nv_nodur.emphasis=4,mood.arousal=1.0"]),
            ["0:12:emphasis_nv_nodur.emphasis=4,mood.arousal=1"],
        )
        with self.assertRaises(ValueError):
            zs.validate_controls(["missing_equals"])
        with self.assertRaises(ValueError):
            zs.validate_controls(["mood.valence=abc"])
        with self.assertRaises(ValueError):
            zs.validate_controls(["mood.valence=1", "mood.valence=2"])
        with self.assertRaises(ValueError):
            zs.validate_control_spans(["10:5:mood.valence=1"])
        with self.assertRaises(ValueError):
            zs.validate_control_spans(["0:5:bad_pair"])

    def test_build_cli_command_with_steering(self) -> None:
        cmd = zs.build_cli_command(
            zonos_bin="/usr/local/bin/zonos3-cli",
            model_path="/models/backbone-ptq.gguf",
            chunk="Hello world.",
            wav_path="/tmp/out.wav",
            embedding_path="/voices/spk.npy",
            max_frames=300,
            lock_file=None,
            steer_path="/models/steer.gguf",
            controls=["delivery.conversational=1.5", "emotions.happy=2"],
            control_spans=["0:5:emphasis_nv_nodur.emphasis=4"],
            control_span_rate=1.2,
            steer_hold=0.35,
            steer_onset=4.0,
            steer_ramp=1.0,
        )
        self.assertIn("--steer", cmd)
        self.assertEqual(cmd[cmd.index("--steer") + 1], "/models/steer.gguf")
        ctrl_indices = [i for i, v in enumerate(cmd) if v == "--control"]
        self.assertEqual(len(ctrl_indices), 2)
        self.assertEqual(cmd[ctrl_indices[0] + 1], "delivery.conversational=1.5")
        self.assertEqual(cmd[ctrl_indices[1] + 1], "emotions.happy=2")
        self.assertIn("--control-span", cmd)
        self.assertEqual(cmd[cmd.index("--control-span") + 1], "0:5:emphasis_nv_nodur.emphasis=4")
        self.assertEqual(cmd[cmd.index("--control-span-rate") + 1], "1.2")
        self.assertEqual(cmd[cmd.index("--steer-hold") + 1], "0.35")
        self.assertEqual(cmd[cmd.index("--steer-onset") + 1], "4")
        self.assertEqual(cmd[cmd.index("--steer-ramp") + 1], "1")

    def test_steering_option_validation(self) -> None:
        parser = zs.build_arg_parser()
        with self.assertRaises(ValueError):
            zs.resolve_and_validate_options(parser.parse_args(["--control-span-rate", "1.5"]))
        with self.assertRaises(ValueError):
            zs.resolve_and_validate_options(parser.parse_args(["--steer-hold", "1.5"]))
        with self.assertRaises(ValueError):
            zs.resolve_and_validate_options(parser.parse_args(["--steer-onset", "-1"]))
        with self.assertRaises(ValueError):
            zs.resolve_and_validate_options(parser.parse_args(["--steer-ramp", "700"]))

        opts = zs.resolve_and_validate_options(
            parser.parse_args([
                "--steer", "/models/steer.gguf",
                "--control", "delivery.conversational=2.0",
                "--control-span", "0:8:mood.valence=2.5",
                "--control-span-rate", "1.0",
                "--steer-hold", "0.5",
                "--steer-onset", "4",
                "--steer-ramp", "1",
            ])
        )
        self.assertEqual(opts["steer_path"], "/models/steer.gguf")
        self.assertEqual(opts["controls"], ["delivery.conversational=2"])
        self.assertEqual(opts["control_spans"], ["0:8:mood.valence=2.5"])
        self.assertEqual(opts["control_span_rate"], 1.0)
        self.assertEqual(opts["steer_hold"], 0.5)
        self.assertEqual(opts["steer_onset"], 4.0)
        self.assertEqual(opts["steer_ramp"], 1.0)

    def test_dry_run_json_includes_steering(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = zs.main([
                "--dry-run", "--json",
                "--text", "Hello world.",
                "--control", "delivery.conversational=1.5",
                "--control-span", "0:5:emphasis_nv_nodur.emphasis=4",
            ])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["controls"], ["delivery.conversational=1.5"])
        self.assertEqual(payload["control_spans"], ["0:5:emphasis_nv_nodur.emphasis=4"])

if __name__ == "__main__":
    unittest.main()
