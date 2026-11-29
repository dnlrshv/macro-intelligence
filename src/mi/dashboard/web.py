"""Cookie-authenticated, read-only HTTP dashboard (no WebSocket or cache controls)."""

from __future__ import annotations

import hmac
from collections.abc import Iterable
from contextlib import asynccontextmanager
from html import escape
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from sqlalchemy import Engine

from mi.api.security import load_token
from mi.core.settings import Settings, get_settings
from mi.dashboard.data import (
    DIMENSIONS,
    DashboardData,
    assemble_forecaster_page,
    assemble_leaderboard,
    assemble_target_history,
)
from mi.db.engine import make_engine

_LOGIN = """<!doctype html><html><head><meta charset="utf-8"><title>Market Intelligence</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{font:16px system-ui;max-width:36rem;margin:12vh auto;padding:1rem;background:#101820;color:#eef}
input,button{font:inherit;padding:.7rem;margin:.4rem 0}input{width:95%}</style></head><body>
<h1>Market Intelligence</h1><p>Enter the private dashboard token to view data.</p>
<form method="post" action="/login"><input name="token" type="password" required autofocus>
<button type="submit">Sign in</button></form></body></html>"""

_REPORT = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport"
content="width=device-width,initial-scale=1"><title>Market Intelligence</title><style>
body{font:15px system-ui;margin:2rem;background:#101820;color:#eef}button,select{font:inherit;padding:.5rem;
margin:.3rem;background:#263746;color:#fff;border:1px solid #567;border-radius:4px}table{border-collapse:collapse;
width:100%;display:block;overflow:auto;margin-top:1rem}td,th{padding:.55rem;border:1px solid #456;text-align:left;
white-space:nowrap}th{position:sticky;top:0;background:#263746}a{color:#9cf}#controls{margin:1rem 0}</style></head>
<body><header><h1>Market Intelligence</h1><a href="/logout">Sign out</a></header>
<nav id="views"></nav><div id="controls"></div><main id="report">Loading…</main><script>
const views=['Leaderboard','Model leaderboard','Forecaster','Target history','Pipeline health','Source coverage','Session health','Annotation progress','Quota status'];let page=views[0];
const el=id=>document.getElementById(id);const safe=v=>String(v??'').replaceAll('&','&amp;').replaceAll('<','&lt;')
.replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#39;');
function options(name,values,initial){return `<label>${name} <select id="${name}">${values.map(v=>
`<option ${v===initial?'selected':''}>${safe(v)}</option>`).join('')}</select></label>`}
function table(rows){if(!rows.length)return '<p>No data is available for this view.</p>';const cols=[...new Set(rows.flatMap(r=>Object.keys(r)))];
return `<table><thead><tr>${cols.map(c=>`<th>${safe(c)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>
`<tr>${cols.map(c=>`<td>${safe(typeof r[c]==='object'?JSON.stringify(r[c]):r[c])}</td>`).join('')}</tr>`).join('')}</tbody></table>`}
async function load(){const params=new URLSearchParams({page});for(const n of ['metric','forecaster','target','dimension','filter','person','institution','topic','region']){
const v=document.getElementById(n)?.value;if(v)params.set(n,v)}const res=await fetch('/data?'+params,{credentials:'same-origin'});
if(!res.ok){location.href='/';return}const data=await res.json();el('controls').innerHTML=data.controls||'';
el('report').innerHTML=data.sections?data.sections.map(s=>`<section><h2>${safe(s.title)}</h2><p>${safe(s.note||'')}</p>${s.text?`<pre>${safe(s.text)}</pre>`:''}${s.rows?table(s.rows):''}</section>`).join(''):table(data.rows||[]);for(const n of ['metric','forecaster','target','dimension','filter','person','institution','topic','region'])
document.getElementById(n)?.addEventListener('change',load)}
for(const v of views){const b=document.createElement('button');b.textContent=v;b.onclick=()=>{page=v;load()};el('views').append(b)}load();
</script></body></html>"""


def _options(name: str, values: Iterable[str | tuple[str, str]], selected: str) -> str:
    label = escape(name)
    choices = []
    for item in values:
        if isinstance(item, tuple):
            val, display = item
        else:
            val = display = item
        is_selected = str(val) == str(selected) or str(display) == str(selected)
        sel = " selected" if is_selected else ""
        choices.append(f'<option value="{escape(str(val))}"{sel}>{escape(str(display))}</option>')
    return f'<label>{label} <select id="{label}">{"".join(choices)}</select></label>'


def create_app(
    *,
    settings: Settings | None = None,
    data: DashboardData | None = None,
    engine: Engine | None = None,
    token: str | None = None,
) -> FastAPI:
    """Build the dashboard, allowing tests to inject its read-only data source."""
    settings = settings or get_settings()
    token = token or load_token(settings)
    owned_engine: Engine | None = None
    if data is None:
        db_engine = engine or make_engine(settings.require_pg_dsn())
        owned_engine = db_engine if engine is None else None
        data = DashboardData(db_engine, settings)

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            if owned_engine is not None:
                owned_engine.dispose()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.dashboard_data = data

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        if request.url.path not in {"/", "/login"}:
            supplied = request.cookies.get("mi_dashboard_token", "").encode("ascii", "ignore")
            if not hmac.compare_digest(supplied, token.encode("ascii")):
                return JSONResponse({"detail": "Authentication required"}, status_code=401)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    async def login_page():
        return _LOGIN

    @app.post("/login")
    async def login(request: Request):
        form = parse_qs((await request.body()).decode("utf-8", "replace"))
        candidate = form.get("token", [""])[0]
        if not hmac.compare_digest(candidate.encode("utf-8"), token.encode("ascii")):
            return HTMLResponse(_LOGIN, status_code=401)
        response = RedirectResponse("/dashboard", status_code=303)
        response.set_cookie(
            "mi_dashboard_token",
            token,
            httponly=True,
            secure=False,
            samesite="strict",
            path="/",
        )
        return response

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard_page():
        return _REPORT

    @app.get("/logout")
    async def logout():
        response = RedirectResponse("/", status_code=303)
        response.delete_cookie("mi_dashboard_token", path="/")
        return response

    @app.get("/data")
    async def dashboard_data(request: Request):
        reader: DashboardData = request.app.state.dashboard_data
        query = request.query_params
        page = query.get("page", "Leaderboard")
        if page == "Leaderboard":
            metrics = reader.leaderboard_metrics()
            metric = query.get("metric", metrics[0] if metrics else "direction")
            records = reader.leaderboard(metric) if metrics else []
            dimension = query.get("dimension", DIMENSIONS[0])
            filtered = [row for row in records if row.get("dimension") == dimension]

            has_person = any(row.get("person") for row in filtered)
            has_institution = any(row.get("institution") for row in filtered)
            has_topic = any(row.get("topic") for row in filtered)
            has_region = any(row.get("region") for row in filtered)

            selected_person = query.get("person") or (
                query.get("filter") if dimension in {"person", "person_topic_region"} else None
            )
            if selected_person == "All":
                selected_person = None
            selected_inst = query.get("institution") or (
                query.get("filter")
                if dimension in {"institution", "institution_topic_region"}
                else None
            )
            if selected_inst == "All":
                selected_inst = None
            selected_topic = query.get("topic") or (
                query.get("filter") if dimension == "topic" else None
            )
            if selected_topic == "All":
                selected_topic = None
            selected_region = query.get("region") or (
                query.get("filter") if dimension == "region" else None
            )
            if selected_region == "All":
                selected_region = None

            rows = assemble_leaderboard(
                filtered,
                person=selected_person if has_person else None,
                institution=selected_inst if has_institution else None,
                topic=selected_topic if has_topic else None,
                region=selected_region if has_region else None,
            )
            controls = _options("metric", metrics, metric) + _options(
                "dimension", list(DIMENSIONS), dimension
            )
            if has_person:
                persons = {}
                for row in filtered:
                    pid = row.get("person")
                    if pid:
                        pname = row.get("forecaster") or row.get("person_name") or str(pid)
                        persons[str(pid)] = str(pname)
                person_options = [
                    (pid, f"{pname} ({pid})" if pname != pid else pid)
                    for pid, pname in sorted(persons.items(), key=lambda item: item[1])
                ]
                controls += _options(
                    "person", [("All", "All"), *person_options], selected_person or "All"
                )
            if has_institution:
                institutions = {}
                for row in filtered:
                    iid = row.get("institution")
                    if iid:
                        iname = row.get("forecaster") or row.get("institution_name") or str(iid)
                        institutions[str(iid)] = str(iname)
                inst_options = [
                    (iid, f"{iname} ({iid})" if iname != iid else iid)
                    for iid, iname in sorted(institutions.items(), key=lambda item: item[1])
                ]
                controls += _options(
                    "institution", [("All", "All"), *inst_options], selected_inst or "All"
                )
            if has_topic:
                available_topics = sorted(
                    {str(row.get("topic")) for row in filtered if row.get("topic")}
                )
                controls += _options("topic", ["All", *available_topics], selected_topic or "All")
            if has_region:
                available_regions = sorted(
                    {str(row.get("region")) for row in filtered if row.get("region")}
                )
                controls += _options(
                    "region", ["All", *available_regions], selected_region or "All"
                )
        elif page == "Forecaster":
            people = reader.forecasters()
            options = [
                (row["forecaster_id"], f"{row['forecaster']} ({row['forecaster_id']})")
                for row in people
            ]
            selected = query.get("forecaster", options[0][0] if options else "")
            rows = assemble_forecaster_page(reader.forecasts(forecaster_id=selected), selected)
            controls = _options("forecaster", options, selected)
        elif page == "Target history":
            targets = reader.targets()
            target = query.get("target", targets[0] if targets else "")
            rows = assemble_target_history(reader.target_history(target)) if target else []
            controls = _options("target", targets, target)
        elif page == "Pipeline health":
            report = reader.health()
            rows = [stage.to_dict() for stage in report.stages]
            rows += [source.to_dict() for source in report.sources]
            controls = f"<p>Generated at {escape(report.generated_at.isoformat())}</p>"
            return {
                "rows": rows,
                "controls": controls,
                "sections": [
                    {"title": "Pipeline stages", "rows": [s.to_dict() for s in report.stages]},
                    {"title": "Source collection", "rows": [s.to_dict() for s in report.sources]},
                    {
                        "title": "Backfill and projected finish",
                        "rows": [report.backfill] if report.backfill else [],
                    },
                    {
                        "title": "Runtime window and deferred work",
                        "rows": [report.window] if report.window else [],
                    },
                ],
            }
        elif page == "Model leaderboard":
            return {
                **reader.model_reports(),
                "controls": "<p>Model results. The forecaster scoreboard remains in Leaderboard.</p>",
            }
        elif page == "Source coverage":
            return {
                **reader.coverage(),
                "controls": "<p>Persisted collector coverage, including never-visited and disabled sources. Last yield is from the last visit.</p>",
            }
        elif page == "Session health":
            result = reader.sessions()
            return {"rows": result["rows"], "controls": f"<p>{escape(result['note'])}</p>"}
        elif page in {"Annotation progress", "Quota status"}:
            from mi.llm.sandbox import SandboxError

            try:
                if page == "Annotation progress":
                    rows = reader.annotation_progress()
                    note = "Current parsed document revisions per configured seat/template/schema. Failed attempts do not complete cells. Off and never-run seats are included."
                else:
                    result = reader.quota()
                    rows, note = result["rows"], result["note"]
            except (ValueError, OSError, SandboxError):
                rows, note = [], f"{page} unavailable. Check panel configuration and accounting."
            return {"rows": rows, "controls": f"<p>{escape(note)}</p>"}
        else:
            return JSONResponse({"detail": "Unknown dashboard view"}, status_code=400)
        return {"rows": rows, "controls": controls}

    return app
