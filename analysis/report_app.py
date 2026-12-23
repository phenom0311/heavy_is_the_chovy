"""Opt-in extension for the integrated app. The upstream checkout stays untouched."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WEB = HERE.parent / "web"


def instrument(source):
    # Use explicit anchors instead of polling DOM or sampling the video playback.
    # Fail at startup if upstream changes any of these integration points.
    hooks = [
        ("function resetLocalStats() {", "finishReport(state.liveState);"),
        ("state.journeys.clear();\n  viewer.updateLive([],[]);",
         "if (state.running && !state.joined) begin(products(),'카메라');"),
        ("state.running = true;", "begin(products(),'카메라');"),
        ("state.visits.observe(noSignal ? [] : stats.people||[],stats.t??performance.now()/1000);",
         "collect(noSignal ? [] : stats.people||[],stats.t??performance.now()/1000,state.visits);"),
        ("async function stopAll() {", "finishReport(state.liveState);"),
        ("if(d.start){\n      info=d;", "begin(products(),'영상 검사');"),
        ("state.visits.observe(d.people,d.frame/info.source_fps,1/info.source_fps);",
         "collect(d.people,d.frame/info.source_fps,state.visits);"),
        ("function endInspection(){", "finishReport(state.liveState);"),
        ("state.referenceFile=chosen?.file;", "begin(products(),'전체 영상');"),
        ("state.visits.observe(f.people,i/data.fps,1/data.fps);",
         "collect(f.people,f.t??i/data.fps,state.visits);"),
        ("indexVideo(data);", "finishReport(data.summary);"),
        ("window.addEventListener('pagehide',()=>{", "finishReport(state.liveState);"),
    ]
    for anchor, call in hooks:
        if source.count(anchor) != 1:
            raise RuntimeError(f"Check web/app.js integration point: {anchor}")
        source = source.replace(anchor, anchor + "\n  " + call)
    return "import {begin, collect, finish as finishReport} from '/report/panel.mjs';\n" + source


def main():
    sys.path.insert(0, str(WEB))
    import server
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, Response

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    script = instrument((WEB / "app.js").read_text(encoding="utf-8"))

    @app.get("/app.js")
    def extended():
        return Response(script, media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/report/{name}")
    def asset(name: str):
        if name == "rules.js":
            path = HERE.parent / "web_demo" / "service-report.js"
        elif name in ("panel.mjs", "session.mjs", "narrative.mjs", "pdf.mjs"):
            path = HERE / name
        else:
            raise HTTPException(404)
        return FileResponse(path, media_type="text/javascript")

    app.mount("/", server.app)
    server.EyeViewServer(server.uvicorn.Config(
        app, host="127.0.0.1", port=8000, log_level="warning")).run()


if __name__ == "__main__":
    main()
