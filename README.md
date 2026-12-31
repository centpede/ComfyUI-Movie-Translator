# ComfyUI-Movie-Translator

**1.6.0 · Dubs films into German · Eight custom nodes · GPL-3.0-only**

Give a film clip a German voice track, fully local. Every line is translated, spoken with the cloned voice of its original speaker and placed where the mouth moves. Music, noise and picture stay untouched.

[Deutsch](docs/README_DE.md) · [Installation](docs/INSTALLATION.md) · [Models](docs/MODELS.md) · [Controls](docs/USAGE.md) · [Privacy](docs/PRIVACY.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

![Three lines of a dialogue in English and German. Each German line has the same speaker and the same position as the original, the music below is unchanged.](docs/images/overview.webp)

**[Watch a complete dubbed short film](https://github.com/centpede/ComfyUI-Movie-Translator/releases/tag/v1.1.3)** · download under *Assets*

<sub>Tears of Steel, (CC) Blender Foundation | mango.blender.org, CC BY 3.0. Changed: English dialogue replaced by AI-generated German voices.</sub>

## What it does

- **Recognizes who says what.** Several speakers in one scene each keep their own voice.
- **Translates dialogue, not words.** A local language model sees the surrounding scene and writes lines a German actor would say.
- **Speaks without an English accent.** The voice comes from the original sound of the film, no training and no separate recording needed. If a person with very little speech still has an accent, a German base voice shows the pronunciation.
- **Fits the picture.** Lines start with the mouth, are adjusted gently in tempo and are never cut off. Lines that are too long are shortened and spoken again.
- **Checks itself.** A second model listens to every take. The report lists only the lines that need your ear.
- **Continues where you stopped.** Change one line and only that line is spoken again.

## First run

1. Follow the [installation](docs/INSTALLATION.md). It covers this package, the voice separation node, the voice model and the paths.
2. Restart ComfyUI and drop [Movie_Translator.json](workflows/Movie_Translator.json) on the canvas.
3. Choose an MP4 or MOV clip in **01** and set its language in **04**.
4. Start Ollama and click **Run**.
5. Step **05** stops before the translation and **07** after it. Check voices, speakers and texts, then click *Save and continue*. Both stops are optional. Watch the result in **10**. The file is also in `output/MovieTranslator/<your film>/`.

![The workflow with the numbered steps from choosing the film to the finished video.](docs/images/workflow.webp)

## Inside the workflow

| Step | What happens |
| --- | --- |
| 01–02 · Film | Check the clip, decode the sound and open the project folder of this film. |
| 03 · Separate voice | Split the sound into voice and everything else. |
| 04 · Recognize | Write down every line with its speaker, then measure when each word is spoken. |
| 05 · Check, optional | Choose voices, give lines to the right person, correct the recognized text. |
| 06 · Translate | Translate the lines with their context. Your corrections and decisions go here. |
| 07 · Check, optional | Correct the German text, speakers and voices. |
| 08 · Speak | Clone each speaker, speak every line in several takes, fit and check them. |
| 09 · Review | Prepare listening files and list doubtful lines. |
| 10 · Video | Replace only the spoken lines. The picture is copied without re-encoding. |

Both optional stops use the same page:

![The page for voices and texts. On the left the list of people, on the right voice samples of the chosen person with pictures.](docs/images/voices.webp)

<sub>Film in the picture: House on Haunted Hill, 1959. More about this page in [Controls](docs/USAGE.md#voices-speakers-and-texts).</sub>

## Requirements and limits

A graphics card with 12 GB of memory is the reference: Windows 11, NVIDIA RTX 4000 Ada Generation Laptop GPU, 64 GB RAM. Other systems have not been verified.

- Films tested up to **75 minutes**, MP4 or MOV, one audio track. Up to 90 minutes are accepted, but untested. Surround sound is mixed down to stereo. A 45 minute clip with 613 lines took about four hours on the reference system, with one take per line.
- Target language **German**. The source language must be supported by the [recognition models](docs/MODELS.md).
- The timing follows the mouth, but lips still form the original sounds.
- Speakers with less than 0.4 seconds of clean speech keep their original sound. People talking at the same time are not separated.
- The accent and mood of a voice sample can carry over into the German voice. Choosing another sample or the German base voice in **05** or **07** helps.
- Translations, speaker recognition and emotions can be wrong. Watch the result before you share it.

## Use it responsibly

This tool clones voices. Use it only with films and voices you have the rights to, and tell your audience that the voices are synthetic.

## Privacy and licensing

No telemetry, no bundled weights, no cloud. Translation runs on your local Ollama. [What is stored where](docs/PRIVACY.md).

Code is licensed under [GPL-3.0-only](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md), [contributing](CONTRIBUTING.md) and [changes](CHANGELOG.md).
