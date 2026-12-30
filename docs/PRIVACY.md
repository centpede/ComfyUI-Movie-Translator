# What is stored, and what leaves the computer?

Nothing leaves the computer during a run. The nodes contact only the Ollama address in `config.json`, by default your own machine. It receives the dialogue as text, never sound or picture. If you enter another address there, the dialogue goes to that machine.

The installation script downloads program code, Python packages and models from GitHub, PyPI, PyTorch and Hugging Face. Afterwards the voice model runs offline.

Stored under `output/MovieTranslator/<film>/`: the original sound, the separated voice, short voice samples of every speaker, pictures of the scenes and features of the faces in them (folder `casting`), your confirmed voices, the transcript, the plan, all takes and the videos. `project.json` contains the path of the source file. Delete the folder when you no longer need it, and look through it before sharing.

ComfyUI keeps its own history and workflow data. Ollama can keep logs.
