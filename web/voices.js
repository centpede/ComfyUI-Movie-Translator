// Opens the voice page inside ComfyUI and continues the workflow afterwards.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const STEPS = { MovieTranslatorOriginal: "original", MovieTranslatorVoices: "german" };
const german = (navigator.language || "").toLowerCase().startsWith("de");
const LABEL = german ? { original: "Stimmen und Originaltext öffnen", german: "Übersetzung und Stimmen öffnen" }
  : { original: "Open voices and original text", german: "Open translation and voices" };
let last = null;        // film of the latest run
let dialog = null;

// The film chosen in the workflow. After a restart there is no latest run yet, and another film may be chosen since.
function chosen(node) {
  const files = new Set();
  const seen = new Set();
  const look = (n) => {
    if (!n || seen.has(n)) return;
    seen.add(n);
    if ((n.comfyClass || n.type) === "LoadVideo") {
      const file = n.widgets?.find((w) => w.name === "file")?.value;
      if (typeof file === "string" && file) files.add(file);
    }
    (n.inputs || []).forEach((_, i) => look(n.getInputNode?.(i)));
  };
  look(node);
  return files.size === 1 ? [...files][0] : null;
}

async function find(node) {
  const file = chosen(node);
  if (!file) return last;        // a loader we do not know: the latest run is the best we have
  const response = await api.fetchApi(`/movie_translator/find?file=${encodeURIComponent(file)}`);
  if (response.status === 404) return null;
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || response.status);
  return (await response.json()).film;
}

function close() {
  dialog?.remove();
  dialog = null;
}

function open(film, step) {
  close();
  dialog = document.createElement("dialog");
  dialog.style.cssText = "width:min(1320px,96vw);height:94vh;max-width:none;max-height:none;padding:0;border:0;background:#1b1a1d;overflow:hidden";
  const frame = document.createElement("iframe");
  frame.src = api.apiURL(`/movie_translator/voices/${encodeURIComponent(film)}/page?step=${step}`);
  frame.title = LABEL[step];
  frame.allow = "autoplay";
  frame.style.cssText = "width:100%;height:100%;border:0;display:block";
  dialog.append(frame);
  dialog.addEventListener("close", close);
  document.body.append(dialog);
  dialog.showModal();
}

window.addEventListener("message", (event) => {
  if (event.origin !== location.origin || event.source !== dialog?.querySelector("iframe")?.contentWindow) return;
  if (event.data === "movie-translator:close") close();
  if (event.data === "movie-translator:continue") {
    close();
    app.queuePrompt(0);
  }
});

app.registerExtension({
  name: "MovieTranslator.Voices",
  setup() {
    api.addEventListener("executed", ({ detail }) => {
      const found = detail?.output?.movie_translator_voices?.[0];
      if (!found) return;
      last = found.film;
      if (found.waiting) open(last, found.step);
    });
  },
  nodeCreated(node) {
    const step = STEPS[node.comfyClass || node.type];
    if (!step) return;
    const button = node.addWidget("button", LABEL[step], null, async () => {
      try {
        const film = await find(node);
        if (film) open(film, step);
        else alert(german ? "Dieser Film war noch nicht bei diesem Schritt. Bitte zuerst auf „Ausführen“ klicken." : "This film has not reached this step yet. Click Run first.");
      } catch (error) {
        alert((german ? "Das hat nicht geklappt: " : "That did not work: ") + error.message);
      }
    });
    button.serialize = false;
  },
});
