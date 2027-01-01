"""The page for voices, speakers and texts, served by ComfyUI itself."""
from pathlib import Path
import re

from .core import casting, config
from .core.files import read_json, sha
from .core.film import Film

WEB = Path(__file__).resolve().parent / "web"
PICTURE = re.compile(r"(picture_\d{5}|person_\d{1,4}_\d)\.jpg")
SAMPLE = re.compile(r"\d{1,10}-\d{1,10}")


def film_of(name):
    """Only project folders directly below the output folder."""
    if not re.fullmatch(r"[\w-]+", name):
        raise FileNotFoundError(name)
    return Film(config.output_root() / name)


def find(source):
    """Name of the project folder of this film, if its voices can already be shown. The content decides, as on import."""
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source.name)
    size, found = source.stat().st_size, []
    for mark in config.output_root().glob("*/casting/casting.json"):
        try:
            film = Film(mark.parent.parent)
        except (OSError, ValueError):
            continue         # not one of ours, or damaged
        if film.project["source"]["bytes"] == size and re.fullmatch(r"[\w-]+", film.folder.name):
            found.append(film)
    if found:
        # Only the folder that the next run uses. A renamed copy such as ..._old belongs to nobody.
        identity = sha(source)
        for film in found:
            if film.project["source"]["sha256"] == identity and film.folder.name.endswith(f"-{identity[:8]}"):
                return film.folder.name
    raise FileNotFoundError(source.name)


def register():
    try:
        from aiohttp import web
        from server import PromptServer
        routes = PromptServer.instance.routes
    except (ImportError, AttributeError):
        return False         # tests and tools import the package without ComfyUI
    base = "/movie_translator/voices/{film}"

    def answer(work):
        async def handler(request):
            import asyncio
            try:
                body = await request.json() if request.method == "POST" else None
                return await asyncio.to_thread(work, request, body)
            except FileNotFoundError:
                return web.json_response(dict(error="Not found. Run the workflow again."), status=404)
            except casting.Outdated:
                return web.json_response(dict(error="outdated"), status=409)
            except (ValueError, KeyError, TypeError) as exc:
                return web.json_response(dict(error=str(exc)), status=400)
        return handler

    def which(request, _):
        import folder_paths
        name = request.query.get("file", "")
        if not name or not folder_paths.exists_annotated_filepath(name):
            raise FileNotFoundError(name)
        return web.json_response(dict(film=find(folder_paths.get_annotated_filepath(name))))

    def page(request, _):
        film_of(request.match_info["film"])
        return web.FileResponse(WEB / "voices.html", headers={"Cache-Control": "no-cache"})

    def data(request, _):
        film = film_of(request.match_info["film"])
        shown = read_json(film.folder / "casting/casting.json")
        if (shown.get("page") != casting.PAGE or shown["state"] != casting.state(film)) and not PromptServer.instance.prompt_queue.currently_running:
            shown = casting.cast(film)[0]
        return web.json_response(shown, headers={"Cache-Control": "no-store"})

    def picture(request, _):
        name = request.match_info["name"]
        path = film_of(request.match_info["film"]).folder / "casting" / name
        if not PICTURE.fullmatch(name) or not path.is_file():
            raise FileNotFoundError(name)
        return web.Response(body=path.read_bytes(), content_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    def sound(request, _):
        key = request.match_info["key"]
        if not SAMPLE.fullmatch(key):
            raise FileNotFoundError(key)
        return web.Response(body=casting.sample(film_of(request.match_info["film"]), key), content_type="audio/wav")

    def save(request, body):
        if request.content_type != "application/json":
            raise ValueError("JSON expected")
        if PromptServer.instance.prompt_queue.currently_running:
            return web.json_response(dict(error="busy"), status=409)
        return web.json_response(dict(state=casting.save(film_of(request.match_info["film"]), body)))

    def divide(request, body):
        if request.content_type != "application/json":
            raise ValueError("JSON expected")
        if PromptServer.instance.prompt_queue.currently_running:
            return web.json_response(dict(error="busy"), status=409)
        return web.json_response(dict(state=casting.divide(film_of(request.match_info["film"]), body)))

    routes.get("/movie_translator/find")(answer(which))
    routes.get(base + "/page")(answer(page))
    routes.get(base + "/data")(answer(data))
    routes.get(base + "/picture/{name}")(answer(picture))
    routes.get(base + "/sound/{key}")(answer(sound))
    routes.post(base + "/save")(answer(save))
    routes.post(base + "/split")(answer(divide))
    return True
