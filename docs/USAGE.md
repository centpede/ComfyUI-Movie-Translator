# Controls

## The film

One MP4 or MOV file with one picture and one audio track. Clips are tested up to 45 minutes and accepted up to 90. Beyond 45, the speech recognition may need more than 12 GB of graphics memory and become very slow or stop. Surround sound is mixed down to stereo. Set the spoken language in **04** in English, for example `English` or `Spanish`.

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

## Decisions

Without decisions, the best take of each line is used. To choose yourself, listen to `review/line_005.wav`. It plays the original first, then T1, T2 and so on.

| Row | Effect |
| --- | --- |
| `4 T2` | Approve take 2 for line 4 |
| `3 redo1` | Record line 3 again. Use `redo2` for the next attempt. |
| `2 original` | Keep the original sound |
| `4 open` | Withdraw a decision |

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
