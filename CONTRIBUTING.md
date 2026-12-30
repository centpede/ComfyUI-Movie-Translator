# Contributing

Run the tests from this folder. They need Python 3.10+, NumPy, SciPy, SoundFile, soxr, OpenCV, Pillow, PyTorch and FFmpeg in PATH, but no graphics card and no models:

```sh
python -B -m unittest discover -s tests -v
```

The tests create a synthetic film and simulate recognition, translation and voice. A passing test says nothing about how a voice sounds, so describe what you listened to when you change timing, prompts or the choice of takes.

Keep solutions general. A rule that fits only one film does not belong here. Do not submit film clips, voice recordings, models, local paths or logs. Example media needs documented rights, including the rights to the voices.
