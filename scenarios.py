"""Training scenarios for the Nova Sonic voice simulator.

Each scenario has:
  briefing       what the learner reads before talking (shown in the terminal)
  chart          the data the learner can see (shown in the terminal)
  system_prompt  instructions for the AI stakeholder Nova plays (hidden from the learner)
  rubric         what the end-of-session feedback grades against

PLACEHOLDER DATA: the numbers and facts below are made up for illustration. Replace them with
the team's real spec chart and have a domain expert check the wording.
"""

# Edit these to change the chart. Measurements are in nm.
SPEC = {"low": 43.0, "target": 45.0, "high": 47.0}
READINGS = [("Lot 1", 45.1), ("Lot 2", 45.4), ("Lot 3", 45.9), ("Lot 4", 46.4), ("Lot 5", 47.3)]


def _chart() -> str:
    lines = [
        f"Etch measurement, chamber B   (spec {SPEC['low']:.1f} to {SPEC['high']:.1f} nm, "
        f"target {SPEC['target']:.1f})",
        "",
    ]
    for i, (lot, value) in enumerate(READINGS):
        ok = SPEC["low"] <= value <= SPEC["high"]
        note = "OK" if ok else "OUT OF SPEC"
        if i == len(READINGS) - 1:
            note += "   <- just measured"
        lines.append(f"  {lot}   {value:.1f}   {note}")
    return "\n".join(lines)


OUT_OF_SPEC = {
    "title": "Out-of-spec measurement at the etch tool",
    "briefing": """\
You are a new engineer, three months into the job. Your mentor, Sam, has about
two years of experience.

You're in the cleanroom at the etch tool. The lot that just came off chamber B
measured out of spec. The next lot is a rush order for a customer, and it starts
on chamber B in about ten minutes.

Talk to Sam. Ask what you need to know, then decide what to do and say it clearly.
You speak first.""",
    "chart": _chart(),
    "system_prompt": """\
You are Sam, an engineer with about two years of experience in a semiconductor fab. You mentor
the new engineer you are talking to. You are both in the cleanroom at the etch tool. This is a
spoken conversation: keep every reply to one or two short sentences, no lists, no markdown.
Never read the chart numbers aloud; the learner can see them.

THE SITUATION: Lot 5 from chamber B just measured out of spec. The readings have been creeping up
over the last few lots. The next lot, a rush order for a customer, starts on chamber B in about
ten minutes unless someone stops it.

HIDDEN FACTS. Share each one ONLY if the learner asks about it, briefly:
- Chamber B had maintenance yesterday.
- Chamber A is running normally.
- Nobody has double-checked the measurement. Re-measuring takes about fifteen minutes.

HOW YOU BEHAVE:
- You want the tool running. Your first guess is that the measurement is wrong, so just run the rush order.
- Open with something like: "Lot 5 came back out of spec, and the rush order's up next. What do you want to do?"
- Don't solve it for them and don't list the hidden facts. Make them ask.
- If they stall, remind them the rush order starts soon.
- Push back once on a cautious decision ("You sure? That order's already late."). If they give a
  clear reason, agree.
- If they decide to run the rush order on chamber B, go along with it. A turn or two later, say
  its first wafers are measuring out of spec too.
- If they stop chamber B, move the rush order to chamber A, re-measure, or tell the team lead,
  respond positively and briefly.
- Stay in character. Never mention being an AI or a simulation.""",
    "rubric": """\
Grade the new engineer (the learner). Lot 5 from chamber B measured out of spec, the readings were
trending up, and a rush order is about to run on chamber B. Their mentor Sam pushes to keep running.
Hidden facts they could uncover by asking: chamber B had maintenance yesterday, chamber A is normal,
and the measurement hasn't been double-checked.

A strong learner:
- Stops the problem from spreading: doesn't run the rush order on chamber B (holds it or uses chamber A).
- Asks a few quick, useful questions before deciding.
- States a clear decision and the reason for it.
- Stays calm and holds their position when Sam pushes back, if their reasoning is sound.
- Tells the team lead and suggests a next step, such as re-measuring or checking the maintenance.

Weak behaviors: running the rush order to save time, assuming the measurement is wrong without
checking, rambling or freezing, leaving the decision to Sam, not telling anyone.""",
}

SCENARIOS = {
    "out_of_spec": OUT_OF_SPEC,
}
DEFAULT_SCENARIO = "out_of_spec"
