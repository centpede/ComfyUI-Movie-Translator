# Changelog

## 1.3.0

- Very short lines between two other voices no longer stay untranslated. They may overlap their neighbors by up to 0.3 seconds.
- A word that the voice model drawls is spoken again until it fits, up to three more times. Only then a single word is replaced by a shorter one.
- The review lists only lines that were misunderstood, not every name that is spelled differently.
- Clips up to 90 minutes are accepted. Beyond 45 minutes a note says that this length is untested.

## 1.2.0

- Clips up to 45 minutes, tested with 613 lines of dialogue.
- Import and analysis need less memory.

## 1.1.3

- A speaker no longer jumps in loudness from line to line. A single stressed word does not decide for a whole line anymore.
- Whispered lines are raised gently.

## 1.1.2

- Each German line is as loud as the original voice, also when the original speaks with pauses.
- Lines that would be lost in music or noise are raised.

## 1.1.1

- The film keeps its original loudness. Before, a single loud moment made the whole film quieter, almost 5 dB in a complete short film.
- Lines with short peaks are now as loud as the original voice.
- Lines the checker could not understand get up to three more takes automatically.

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
