# Controls

## The film

One MP4 or MOV file with one picture and one audio track. Films are tested up to 75 minutes and accepted up to 90. Beyond 25 minutes, the speech recognition works in overlapping sections and compares the voices afterwards. Surround sound is mixed down to stereo. Set the spoken language in **04** in English, for example `English` or `Spanish`.

This command turns most other video files into a suitable one without touching the picture:

```sh
ffmpeg -i film.mkv -map 0:v:0 -map 0:a:0 -c:v copy -c:a aac -b:a 256k -ac 2 film.mp4
```

## Long clips

Speaking takes most of the time, about 10 seconds per take on the reference system, with two takes per line. Set `takes_per_line` to 1 for a quick first look. The node shows the progress. You can cancel at any time: the next **Run** continues with the translated lines and finished takes. A 45 minute clip needs about 3 GB in the project folder.

If people interrupt each other, the new speaker keeps the beginning. Very short words under another voice stay original and are listed under **Recognized speech**.

## Style

Optional. One or two sentences about the film help with tone and forms of address:

```text
Quiet drama. Two estranged brothers, they use du. Short, restrained sentences.
```

A new style or model translates all automatic lines again. Lines you corrected or approved stay.

## Corrections

One per row: `number | German text | speaker`. The number is shown under **Translation**.

```text
5 | Dürfen wir uns kurz vorstellen?
12 | - | S02
```

The first row changes a text. The second keeps the text and gives line 12 to speaker S02. A dash keeps a field. Corrections are stored with the film, so you can clear the field after a run.

## Voices, speakers and texts

Two optional stops use the same page. **05** stops once per film, before the translation, and shows the recognized text. **07** stops after every new translation and shows the German text. The button in each step opens its page again later, also right after starting ComfyUI. It opens the film chosen in **01**.

The list on the left shows all people, the right side only the one you have chosen. Every change is stored at once. *Undo* takes back the last steps.

![The tab for voices. On the left the list of people, on the right voice samples of the chosen person with a picture, the text and a play button.](images/voices.webp)

![The tab for lines. Every line shows its picture, the German text, the original text, the time and a button to edit the text.](images/lines.webp)

<sub>Film in the pictures: House on Haunted Hill, 1959.</sub>

The page follows the language of the browser, German or English. The pictures show it in German.

- *Voice*: every person speaks with 6 to 10 seconds of original sound. Listen and tick what you like, up to 12 seconds. Lines you do not tick are spoken as usual. Without a choice the sample is automatic.
- *Kind of voice*: see [Short voice samples](#short-voice-samples). The page warns before it continues if there is enough speech of a person, but less than 6 seconds are ticked.
- *Split line*: if two people ended up in one line, open *Edit text* and click the first word of the second person. Both parts are translated again. *Join parts* takes it back. If the line was part of a voice sample, that person is spoken again.
- *Lines*: click lines to give them to another person, hold Shift for several. *Merge* joins two numbers of the same person. Neither changes the voice of the person who receives them.
- *Edit text* in **05** corrects what was recognized. Only this line is translated again. If its German text was written by hand, it stays, and **07** marks the line.
- *Edit text* in **07** corrects the translation. The allowed length is an estimate from the time the line has. A text within the limits can still turn out too long when it is spoken. The report under **08** and **09** names such lines.
- *Reset to default* affects only the chosen person: samples, assignments, and the texts of this page. The name stays.
- The page overrules older rows in corrections. A row you change later counts again.
- Another sample means that all lines of this person are spoken again.
- Samples are stored as times in the film, in `voices.json`. They stay valid if the numbers of lines or people change.
- *confirm* off: no stop. What you have changed before stays in use.

The face search only compares pictures within this film. It does not know who anybody is, and often somebody can be seen who does not speak. Listen before you confirm.

## Short passages of a known person

The recognition sometimes takes a few short lines for a new person. After the recognition, the program compares everybody with less than 9 seconds of clean speech with the people it knows from longer passages, before and after in the film. Such lines are given to a known person if the voice clearly fits, or if the voice fits best and the face of this person is seen in at least half of the lines. On the page they count as moved, and *Reset to default* takes that back.

Uncertain cases stay separate, and the page says who sounds alike. A single word says little about a voice, so without the face it stays on its own. This happens once per recognition, never in a film that was already checked by hand or spoken. Corrected lines stay as they are.

## Short voice samples

A very short sample often carries the accent of the original language into the German voice. So the amount of clean speech of each person in the whole film decides:

- **9 seconds or more:** the original voice, as before. Finished takes stay valid.
- **Less:** the person first speaks with the original voice. The model that checks the takes also tells which language it hears. If more than a quarter of the words of a person do not sound German or are not understood, the whole person is spoken again after a German base voice. `takes/accents.json` in the folder of the film remembers this, delete it to try again.

With a base voice, for every line the phrase that best matches pitch and force of the original line is chosen, followed by the original line itself for its mood. The sound of the voice still comes from the person. Such lines get at least three takes, and the one closest to the original line wins. If none is understood, other base voices are tried and finally the original voice alone.

Lines with a few clipped values (up to 0.1 percent) count as clean speech if a person has less than 6 seconds without them.

Change the limit with `original_voice_seconds` in `config.json`. `0` switches the base voices off. On the page, each person can be set to one kind of voice. The base voices are in `base_voices/de`: ten men, ten women, ten boys and ten girls of different ages, each with four short sentences in four moods. They are synthetic, and nothing has to be installed for them. Without that folder everybody keeps the original voice.

## Groups

The voice model always makes one person out of a sample, even if a whole class or an audience can be heard in it. Give a line that a group says together to a person of its own, and set the kind of voice on the page to a group: men and women, men, women or children. Six German base voices of different ages then say the line, in the same rhythm but not exactly at the same moment.

This is never chosen automatically. The sound of the original group is not imitated, and no voice sample is needed. Each take of such a line takes about six times as long.

## Decisions

Without decisions, the best take of each line is used. To choose yourself, listen to `review/line_005.wav`. It plays the original first, then T1, T2 and so on.

| Row | Effect |
| --- | --- |
| `4 T2` | Approve take 2 for line 4 |
| `3 redo1` | Record line 3 again. Use `redo2` for the next attempt. |
| `2 original` | Keep the original sound |
| `4 open` | Withdraw a decision |

**Own recording.** To use a sound file of your own for a line, put it into the folder of the film as `own/0h40m38s.wav`, named after the time at which the line starts. It is fitted and checked like a take and always preferred, unless you approve another take. Remove the file to go back.

Changing a text withdraws its approval. Remove the old decision then.

## Speaking and export

| Input | Default | Effect |
| --- | --- | --- |
| takes_per_line | 2 | More takes give more choice and take longer. |
| start_seed | 42 | Another number gives other takes. |
| approved_only | off | On: only approved takes go into the video, all other lines stay original. |

## The report

| Word | Meaning |
| --- | --- |
| similar | Sounds almost like the text, often just a name spelled differently |
| mismatch | Something else was heard |
| ending_unclear, ending_unchecked | The last word was not confirmed |

## The project folder

`output/MovieTranslator/<film>-<code>/` holds the finished videos, the plan, all takes and the listening files. The same film always continues in the same folder, even after you rename the file. Delete the folder to start over, then restart ComfyUI.

## Numbers

Numbers are written out before speaking: `1.948`, `1948`, `15:30`, `3,5`, `3. Mai`, `5 %`. The text in the plan stays as it is.
