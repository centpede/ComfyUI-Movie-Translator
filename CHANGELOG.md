# Changelog

## 1.7.0

- New kind of voice on the page: a group. A line that a class, an audience or a crowd says together is spoken by six German base voices instead of a single person. There are groups of men and women, men, women, and children. It is set by hand, all other voices and finished takes stay as they are.

## 1.6.1

- A few clipped values no longer exclude a line as a voice sample. In a loudly mixed film, a person whose only line had a single clipped value kept the original sound, and another one could get the voice of whoever said the lines moved to them. Slightly clipped lines (up to 0.1 percent of the values) now count if a person has less than 6 seconds of clean speech without them. Everybody else keeps the same voice, and finished takes stay valid.

## 1.6.0

- Less accent for people with little speech. A person with less than 9 seconds of clean original speech in the whole film speaks with the original voice first. Only if that does not sound German, a German base voice shows pronunciation and mood, while the sound still comes from the original. Everybody else speaks as before, and finished takes stay valid. The limit is `original_voice_seconds` in `config.json`, `0` switches it off.
- The package contains forty synthetic German base voices: men, women, boys and girls of different ages, each in several moods. No further model is needed.
- Short passages of a known person are recognized by voice and face, before and after the longer ones, and given to this person. Uncertain cases are marked on the page. Films that were already checked or spoken stay as they are.
- The page shows which kind of voice each person gets, and it can be set by hand.
- Warning before continuing if there is enough speech of a person, but too little of it is ticked as a sample.
- A line with two people in it can be split on the page, and joined again.
- If no take of a line passes the check, the best understood one is used. Before, the choice among them was arbitrary, so a garbled take could win over one in which every word was understood.

## 1.5.3

- Shouts keep more of their loudness. A line that is clearly louder than the scene and also higher than the usual voice of its speaker gets up to 3 dB more.
- An own recording can replace a line: `own/0h40m38s.wav` in the folder of the film, named after the time of the line.

## 1.5.2

- New page for voices and texts: a list of all people, and only one person at a time. Ticks count at once, there is nothing to confirm anymore. Changing one person never affects the choice of another.
- Two optional stops: **05** before the translation for voices, speakers and the recognized text, **07** after it for the German text, speakers and voices. Workflows from 1.5.0 and 1.5.1 keep working and have the second stop.
- Texts can be changed on the page. A corrected original text is translated again, German texts written by hand are never overwritten. The page shows how long a German text may be.
- *Reset to default* for a single person, and *Undo* for several steps.
- Every person can have a name or role, also without a chosen voice.
- The button works right after starting ComfyUI. It opens the film chosen in the workflow, not simply the one of the latest run.

## 1.5.1

- After choosing another voice sample, all lines of this person use it. Before, a take with the old voice could win if it had the better score, so one person spoke with two voices.
- Merging two numbers or moving lines no longer changes the automatic sample of the person who receives them. Before, a single long scream could become the sample for all lines.

## 1.5.0

- New step **Confirm the voices**: pictures and voice samples of every person. Listen, choose, confirm. Optional, and it stops only once per film.
- Lines can be given to another person there, and two numbers of the same person can be merged.
- Confirmed samples are kept as times in the film, so a new recognition does not change a voice.
- Without a choice every voice stays exactly as in 1.4.0, and finished takes are reused.

## 1.4.0

- Word times and take checking run directly on `transformers` 5.27 or newer. The package `qwen-asr`, which required version 4.57.6, is no longer needed.
- The two Qwen models are needed in the versions ending in `-hf`.
- Films longer than 25 minutes are recognized in overlapping sections of up to 20 minutes. In one piece, the time stamps of a 75 minute film slipped by half a minute near the end, and the recognition took more than three hours.
- The same person keeps one number in all sections. Voices are compared with the speaker model that Confucius4-TTS already contains. Two people under one number are separated if their voices differ clearly.
- A section with slipped time stamps is recognized again in two halves. What still does not fit is named in the report.
- The German voices are more even: no more jumps between two speakers of a scene, or because of a single loud or barely audible original line.
- The word "Gag" is pronounced as in German.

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
