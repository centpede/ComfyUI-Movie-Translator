# Troubleshooting

| Symptom | Check |
| --- | --- |
| Red or missing nodes | Folder name, start log and allowlist. Red MelBand nodes need ComfyUI-MelBandRoFormer. |
| `… not found … config.json` | The message names the missing file. Correct this entry in `config.json`. |
| `config.json is not valid JSON` | Write paths with `/`, and put no comma after the last entry. |
| `Ollama is not reachable` | Start Ollama. `ollama list` must show the model. |
| `Ollama error 404` | Run the `ollama pull` command from the message. |
| `Confucius4-TTS is not installed` | Run the installation script, or correct `confucius_dir`. |
| `Exactly one video and one audio track` | Export the clip with a single track, for example with the command in [Controls](USAGE.md#the-film). |
| `corrections, row 1` | Write only `5 \| German text`, without the name of the field. |
| A line stays English | The report under **Result** gives the reason. Usually the text is too long: enter a shorter one in corrections. |
| Wrong voice for a line | Assign the speaker, for example `12 \| - \| S02`. |
| **05** or **07** shows no faces | The report there names the reason: OpenCV or a [model](MODELS.md) is missing. |
| Wrong pronunciation | Write the word the way it sounds, or record again with `redo1`. |
| All takes failed | Read the newest `batch-….log` in the `takes` folder of the film. |
| Out of memory | Close other programs that use the graphics card. |

For a bug report, add the message, the versions of ComfyUI and this package, and the smallest clip that shows the problem. Do not upload clips you have no rights to.
