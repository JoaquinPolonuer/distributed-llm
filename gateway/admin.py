"""What the admin panel shows, as plain data. Pure functions, no I/O.

The gateway gathers live membership, the plan, people and the ledger; these
functions merge them into the JSON the panel renders, so the rules (what
"lending" means, who owns a Mac, what a team spent) are tested without HTTP.
Nothing here carries prompt or answer text.
"""
from __future__ import annotations

from .membership import Node, State
from .placement import Plan

# The pill shown for each Mac, in the order the panel sorts them.
FLEET_STATES = ("lending", "idle", "owner_working", "suspect", "offline")


def role_of(node_id: str, plan: Plan | None) -> dict:
    if plan is not None:
        for stage in plan.stages:
            if stage.node == node_id:
                return dict(role="stage", layers=[stage.start, stage.stop])
        if plan.drafter == node_id:
            return dict(role="drafter", layers=None)
    return dict(role="standby", layers=None)


def fleet_state(node: Node | None, role: str) -> str:
    """lending: holds part of the model or drafts; idle: could lend, has nothing to do;
    owner_working: the owner policy limits or withholds it; suspect; offline."""
    if node is None or node.state is State.GONE:
        return "offline"
    if node.state is State.SUSPECT:
        return "suspect"
    if role in ("stage", "drafter"):
        return "lending"
    if node.state is State.DRAINING or node.offer != "full":
        return "owner_working"
    return "idle"


def nodes_view(live: list[Node], known: list[dict], plan: Plan | None, owners: dict,
               today: dict, week: dict, *, now_wall: float, now_mono: float) -> list[dict]:
    """One row per Mac: live ones first-hand, plus Macs seen before that are not live now.

    `owners`: node id -> Person. `today`/`week`: ledger contribution per node.
    `known`: ledger rows (id, label, host, last_seen wall time).
    """
    seen = {row["id"]: row for row in known}
    rows = []
    for node in live:
        role = role_of(node.id, plan)
        if node.static:
            # No heartbeats: up now if alive, else when the ledger last saw it up.
            last_seen = (now_wall if node.state is State.ALIVE
                         else seen.get(node.id, {}).get("last_seen"))
        else:
            # Membership keeps monotonic times; convert to wall time for the panel.
            last_seen = now_wall - max(0.0, now_mono - node.last_seen)
        rows.append(_row(node.id, node.label, node, role, owners.get(node.id), today, week,
                         last_seen=last_seen, static=node.static))
    live_ids = {n.id for n in live}
    for node_id, row in seen.items():
        if node_id not in live_ids:
            rows.append(_row(node_id, row["label"], None, role_of(node_id, None),
                             owners.get(node_id), today, week, last_seen=row["last_seen"],
                             static=False))
    rows.sort(key=lambda r: (FLEET_STATES.index(r["state"]), r["label"].lower()))
    return rows


def _row(node_id, label, node, role, owner, today, week, *, last_seen, static) -> dict:
    info = node.info if node is not None else {}
    state = fleet_state(node, role["role"])
    return dict(
        id=node_id, label=label, state=state, live=node is not None,
        membership=node.state.value if node else "gone", offer=node.offer if node else None,
        role=role["role"], layers=role["layers"],
        # What it lends now: nothing while offline or kept by its owner.
        memory_gb=(round(node.memory_bytes / 2**30, 1)
                   if node and state != "offline" and node.offer != "none" else 0.0),
        reason=info.get("reason"), static=static, last_seen=last_seen,
        owner=None if owner is None else dict(id=owner.id, name=owner.name, team=owner.team),
        today=_contribution(today.get(node_id)), week=_contribution(week.get(node_id)))


def _contribution(row: dict | None) -> dict:
    row = row or {}
    return dict(tokens=int(row.get("tokens") or 0),
                online_s=round(row.get("online_s") or 0.0, 1),
                lending_s=round(row.get("lending_s") or 0.0, 1))


def people_view(people: list, usage_today: list[dict], owners_nodes: dict) -> list[dict]:
    """People with today's usage and their Mac's label."""
    spent = {u["who"]: u for u in usage_today}
    rows = []
    for p in people:
        u = spent.get(p.id, {})
        rows.append(dict(p.to_dict(),
                         node_label=owners_nodes.get(p.node_id) if p.node_id else None,
                         tokens_today=int(u.get("tokens") or 0),
                         requests_today=int(u.get("requests") or 0)))
    return rows


def usage_view(by_person: list[dict], by_team: list[dict], people: dict, teams: dict,
               days: int) -> dict:
    """Totals for the period. `people`: id -> Person; `teams`: name -> Team (limits)."""
    def clean(row):
        return dict(requests=int(row["requests"] or 0), tokens=int(row["tokens"] or 0),
                    prompt_tokens=int(row["prompt_tokens"] or 0),
                    completion_tokens=int(row["completion_tokens"] or 0),
                    failures=int(row["failures"] or 0), failovers=int(row["failovers"] or 0),
                    last=row["last"], tok_s=_rate(row.get("timed_tokens"), row.get("timed_s")),
                    wait_s=_round(row.get("wait_s")), max_wait_s=_round(row.get("max_wait_s")))

    persons = []
    for row in by_person:
        person = people.get(row["who"])
        name = person.name if person else ("Clave del equipo" if row["who"] is None
                                           else row["who"])
        persons.append(dict(clean(row), id=row["who"], name=name, team=row["team"]))
    team_rows = []
    for row in by_team:
        team = teams.get(row["who"])
        team_rows.append(dict(clean(row), name=row["who"],
                              tokens_per_day=team.tokens_per_day if team else None))
    persons.sort(key=lambda r: -r["tokens"])
    team_rows.sort(key=lambda r: -r["tokens"])
    return dict(days=days, people=persons, teams=team_rows)


def _round(seconds) -> float | None:
    return None if seconds is None else round(seconds, 1)


def _rate(tokens, seconds) -> float | None:
    return round(tokens / seconds, 2) if tokens and seconds else None


def plan_view(plan: Plan | None) -> dict | None:
    if plan is None:
        return None
    return dict(model=plan.model, generation=plan.generation, reason=plan.reason,
                stages=[dict(node=s.node, start=s.start, stop=s.stop) for s in plan.stages],
                drafter=plan.drafter)


def answers_view(rows: list[dict], people: dict) -> list[dict]:
    """Recent answers from the ledger: who, team, tokens, status. Never text."""
    out = []
    for r in rows:
        person = people.get(r["person"])
        out.append(dict(id=r["id"], t=r["t"], person=r["person"],
                        name=person.name if person else None, team=r["team"],
                        model=r["model"], prompt_tokens=r["prompt_tokens"],
                        completion_tokens=r["completion_tokens"], status=r["status"],
                        seconds=r["seconds"], wait_s=_round(r["wait_s"]),
                        tok_s=_rate(r["completion_tokens"], r["seconds"])
                        if r["status"] == "done" else None,
                        failovers=r["failovers"], served_by=r["served_by"]))
    return out
