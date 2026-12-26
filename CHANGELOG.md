# Changelog

## 1.1.0

- Clips up to 15 minutes instead of 3.
- A stopped run continues with the lines and takes that are already finished.
- Progress in the translation and speaking nodes.
- Surround sound is accepted and mixed down to stereo.
- People who interrupt each other no longer stop the analysis.
- Files whose picture or sound starts slightly later are accepted and stay in sync.

## 1.0.0

- Six nodes and one workflow from the film to the finished video.
- Speaker recognition, scene-aware translation and voice cloning with Confucius4-TTS.
- Lines follow the movement of the mouth. Lines that are too long are shortened and spoken again.
- Numbers, times and dates are written out before speaking.
- Every take is checked. The report lists only doubtful lines.
- One project folder per film. Corrections and decisions are kept.
- Paths are set once in `config.json`.
