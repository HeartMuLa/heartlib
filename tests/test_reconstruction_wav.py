"""Exercise WAV output with synthetic audio and no model weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from examples.run_music_reconstruction import _write_verified_wav


class ReconstructionWavTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "output.wav"
        self.audio = np.array([[0.25, -0.25], [-0.5, 0.5]], dtype=np.float32)
        self.sample_rate = 48000

    def test_replaces_destination_with_readable_pcm24_stereo(self):
        self.path.write_bytes(b"old destination")
        _write_verified_wav(self.path, self.audio, self.sample_rate)

        info = sf.info(self.path)
        self.assertEqual((info.format, info.subtype), ("WAV", "PCM_24"))
        self.assertEqual((info.samplerate, info.channels, info.frames), (48000, 2, 2))
        written, _ = sf.read(self.path, dtype="float32", always_2d=True)
        np.testing.assert_array_equal(written, self.audio)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_verification_failure_preserves_destination(self):
        self.path.write_bytes(b"old destination")
        write = sf.write

        def write_short_wav(path, output, sample_rate, **kwargs):
            write(path, output[:-1], sample_rate, **kwargs)

        with patch.object(sf, "write", side_effect=write_short_wav):
            with self.assertRaisesRegex(RuntimeError, "format or length"):
                _write_verified_wav(self.path, self.audio, self.sample_rate)

        self.assertEqual(self.path.read_bytes(), b"old destination")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_write_failure_cleans_up_partial_file(self):
        def fail_after_writing(path, *args, **kwargs):
            path.write_bytes(b"partial output")
            raise OSError("simulated write failure")

        with patch.object(sf, "write", side_effect=fail_after_writing):
            with self.assertRaisesRegex(OSError, "simulated write failure"):
                _write_verified_wav(self.path, self.audio, self.sample_rate)

        self.assertEqual(list(self.path.parent.iterdir()), [])
