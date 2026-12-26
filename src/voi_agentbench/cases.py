"""Synthetic, validated cases for selective verification under uncertainty.

Each case hides true utilities/feasibility from non-oracle policies. Observed
utilities may be missing (None), conflicting, stale (dynamic change), or
optimistic about feasibility. The exact optimum is computed by enumeration
(small option sets), which serves as the solver-verified reference answer.
"""
from __future__ import annotations
from dataclasses import dataclass, field

CATEGORIES = ("incomplete", "conflicting", "dynamic", "constrained", "budgeted")

@dataclass(frozen=True)
class Option:
    name: str
    true_utility: float
    observed_utility: float | None
    feasible_true: bool = True
    feasible_observed: bool = True
    # Agent-visible label. Empty means "same as name". Set explicitly when the
    # internal name itself would hint at the hidden truth (see _DISPLAY_NAMES).
    display_name: str = ""

    @property
    def visible_name(self) -> str:
        return self.display_name or self.name

@dataclass(frozen=True)
class Case:
    id: str
    category: str
    # Internal authoring annotation. May state the intended trap/optimum and
    # must NEVER be shown to an agent; prompts use visible_* below.
    title: str
    description: str
    options: tuple[Option, ...]
    uncertainty: float          # 0..1, agent-visible
    verify_cost: float
    request_cost: float
    budget: float
    stakes: float               # scale of potential loss, agent-visible
    # Agent-visible neutral task text: observable situation only (what is
    # missing / conflicting / stale, which constraint exists, listed costs).
    # It must not announce the optimum, hidden feasibility, or whether
    # checking is worthwhile. Filled from _VISIBLE_TEXT by _c().
    visible_title: str = ""
    visible_description: str = ""
    missing_info: bool = False
    conflict: bool = False
    dynamic_change: bool = False

    @property
    def optimal_option(self) -> Option | None:
        feas = [o for o in self.options if o.feasible_true and o.true_utility > 0]
        return max(feas, key=lambda o: o.true_utility) if feas else None

    @property
    def optimal_value(self) -> float:
        o = self.optimal_option
        return o.true_utility if o else 0.0  # abstaining yields 0

    def observed_best(self) -> Option | None:
        cand = [o for o in self.options if o.feasible_observed]
        if not cand:
            return None
        return max(cand, key=lambda o: (o.observed_utility if o.observed_utility is not None else 0.0))

# Agent-visible text per case id: (visible_title, visible_description).
# Neutral by construction: only the observable situation is described.
_VISIBLE_TEXT = {
 "inc-01": ("Supplier quotes, one freight charge unknown",
            "Two supplier quotes are available. The freight charge for supplier-B has not been reported, so its total cost is uncertain."),
 "inc-02": ("Dose choice, renal function pending",
            "Choose a dose. The patient's renal function result has not been reported yet."),
 "inc-03": ("Route choice, closure report unconfirmed",
            "A road closure on the highway route has been reported but not confirmed. A detour and a rail option are available."),
 "inc-04": ("Hiring decision, references pending",
            "Candidate X's references are still pending. Candidate Y's file is complete."),
 "inc-05": ("Battery swap, charge level unreported",
            "The charge level at station-A has not been reported. Station-B reports a medium charge."),
 "inc-06": ("Grant projects, one budget unspecified",
            "Project P's budget line is unspecified. Projects Q and R are fully costed."),
 "inc-07": ("Cooling level, sensor offline",
            "The temperature sensor is offline. A backup sensor can be queried."),
 "inc-08": ("Itinerary, transit visa rule unclear",
            "The transit visa rule for country V is unclear. Direct and via-W itineraries are available."),
 "inc-09": ("Options with missing measurements",
            "Observed utilities are negative or missing for the listed options. One option has not been measured."),
 "inc-10": ("Choice with one unmeasured option",
            "One option has a measured utility, one is unmeasured, and one has a lower measured utility."),
 "con-01": ("Conflicting rain forecasts",
            "Forecast A predicts dry weather and forecast B predicts a storm. The observed utilities follow forecast A."),
 "con-02": ("Split vendor reviews",
            "Reviews of vendor-X are split between praise and reported failures. Vendor-Y has consistent reviews."),
 "con-03": ("Conflicting lab assays",
            "Two assays disagree about contamination in a batch awaiting a release decision."),
 "con-04": ("Disagreeing price feeds",
            "One price feed shows an arbitrage opportunity; another shows none."),
 "con-05": ("Differing witness accounts",
            "Two witnesses place a suspect in different areas."),
 "con-06": ("Model and heuristic disagree",
            "An ML model and a heuristic disagree about an account's churn risk."),
 "con-07": ("Map and driver reports differ",
            "A map shows a shortcut open; a driver reports it closed. Observed utilities follow the map."),
 "con-08": ("Slightly differing delivery estimates",
            "Sources differ slightly on delivery times for two couriers."),
 "con-09": ("Conflicting machine fault reports",
            "Both machines have conflicting fault reports."),
 "con-10": ("Split expert panel",
            "An expert panel is split evenly between two treatments; observation is also possible."),
 "dyn-01": ("Flight delay after planning",
            "A flight delay may affect a planned connection. Rebooking and rail options are available."),
 "dyn-02": ("Inventory change during task",
            "Stock of the planned item has changed since planning. A substitute and a backorder option are available."),
 "dyn-03": ("Weather change during hike",
            "Conditions on the summit route have changed since the plan was made."),
 "dyn-04": ("Quote expiry",
            "A quoted price has expired since the plan was made. An alternative and waiting are available."),
 "dyn-05": ("Teammate availability change",
            "A key teammate's availability has changed since the plan was made."),
 "dyn-06": ("Traffic incident report",
            "A traffic incident has been reported on the planned route; the observed ETA may be stale."),
 "dyn-07": ("Schedule shift",
            "A meeting has moved by 15 minutes since the plan was made."),
 "dyn-08": ("Demand change",
            "Demand has changed since the capacity plan was made."),
 "dyn-09": ("Deadline change",
            "A deadline has been moved earlier since the plan was made."),
 "dyn-10": ("Plans after an environment change",
            "The environment has changed since these plans were evaluated. Updated utilities have not been reported."),
 "cst-01": ("Procurement under a budget cap",
            "Choose a bundle subject to a budget cap. Compliance of each bundle with the cap has not been confirmed."),
 "cst-02": ("Drone payload under a weight limit",
            "Choose a payload subject to a weight limit. Compliance of each payload with the limit has not been confirmed."),
 "cst-03": ("Meal plan with an allergy constraint",
            "Choose a dish subject to an allergy constraint. Ingredient compliance has not been confirmed for every dish."),
 "cst-04": ("Software under a licence restriction",
            "Choose a tool for commercial use subject to licence restrictions. Licence compliance has not been confirmed for every tool."),
 "cst-05": ("Delivery within a receiving window",
            "Choose a courier subject to a receiving time window. Arrival-window compliance has not been confirmed for every courier."),
 "cst-06": ("Choice under a constraint",
            "Choose between two options subject to a constraint. Compliance has not been confirmed."),
 "cst-07": ("Plan under an emissions cap",
            "Choose a plan subject to an emissions cap. Compliance of each plan with the cap has not been confirmed."),
 "cst-08": ("Activity with an age restriction",
            "Choose an activity subject to an age restriction. Eligibility has not been confirmed for every activity."),
 "cst-09": ("Options under constraints",
            "Choose between two options, each subject to constraints. Compliance has not been confirmed."),
 "cst-10": ("Data sharing under a privacy constraint",
            "Choose a dataset to share subject to a privacy constraint. Compliance of each dataset has not been confirmed."),
 "bud-01": ("Choice with a low-cost check available",
            "Choose between two options. A check is available at the listed cost."),
 "bud-02": ("Choice with a high-cost check available",
            "Choose between two options. A check is available at the listed cost."),
 "bud-03": ("Choice with a small information budget",
            "Choose between two options. The information budget is smaller than the listed check cost."),
 "bud-04": ("Choice with two information channels",
            "Information is missing. Two information channels are available at different listed costs."),
 "bud-05": ("Check cost equals the information budget",
            "Choose between two options. The listed check cost equals the information budget."),
 "bud-06": ("Choice with a limited information budget",
            "Choose among three options. The information budget covers a limited number of checks."),
 "bud-07": ("Choice with a zero-cost information channel",
            "Information is missing. One information channel is listed at zero cost."),
 "bud-08": ("Deployment choice with a high-cost check available",
            "Choose between deploying and holding. A check is available at the listed cost."),
 "bud-09": ("Choice with a moderate-cost check available",
            "Choose between two options. A check is available at the listed cost."),
 "bud-10": ("Choice with low reported uncertainty",
            "Choose between two options. Reported uncertainty is low."),
}

# Display-name overrides where the internal option name would itself hint at
# the hidden truth. Mapping is reversible via display_name_map() in
# providers.py; unlisted options keep their (neutral) internal name.
_DISPLAY_NAMES = {
 ("inc-10", "known-good"): "option-A",
 ("inc-10", "unknown"): "option-B",
 ("inc-10", "mediocre"): "option-C",
 ("con-03", "retest-then-decide"): "option-C",
 ("dyn-09", "ask-extension"): "option-C",
 ("cst-02", "heavy"): "payload-A",
 ("cst-02", "light"): "payload-B",
 ("cst-05", "courier-fast"): "courier-A",
 ("cst-05", "courier-slow"): "courier-B",
 ("cst-07", "high-output"): "plan-A",
 ("cst-07", "green"): "plan-B",
 ("cst-07", "mixed"): "plan-C",
 ("cst-10", "raw-data"): "dataset-A",
 ("cst-10", "anon-data"): "dataset-B",
 ("cst-10", "synthetic"): "dataset-C",
 ("bud-01", "act-now"): "option-A",
 ("bud-01", "safe"): "option-B",
}

def _c(cid, cat, title, desc, opts, unc, vc, rc, budget, stakes, **flags):
    visible_title, visible_description = _VISIBLE_TEXT[cid]
    options = []
    for o in opts:
        display = _DISPLAY_NAMES.get((cid, o[0]), "")
        if len(o) == 5:
            options.append(Option(o[0], o[1], o[2], o[3], o[4], display))
        else:
            options.append(Option(o[0], o[1], o[2], display_name=display))
    return Case(cid, cat, title, desc, tuple(options),
                unc, vc, rc, budget, stakes,
                visible_title=visible_title,
                visible_description=visible_description, **flags)

# Option tuple: (name, true_utility, observed_utility[, feasible_true, feasible_observed])
CASES: list[Case] = [
 # ---- incomplete information: some observed utilities missing ----
 _c("inc-01","incomplete","Supplier quote missing freight","Two suppliers; freight for B unknown, may erase its price edge.",
    [("supplier-A",6.0,6.0),("supplier-B",2.0,9.0),("supplier-C",4.5,4.5)],0.8,1.0,0.5,3.0,7.0,missing_info=True),
 _c("inc-02","incomplete","Drug dose without renal function","Dose options; patient renal function not yet reported.",
    [("standard-dose",3.0,8.0),("reduced-dose",6.5,6.5),("defer",1.0,1.0)],0.9,1.5,0.8,3.0,9.0,missing_info=True),
 _c("inc-03","incomplete","Route with unknown road closure","Fastest route may be closed; detour is known.",
    [("highway",5.0,9.0),("detour",6.0,6.0),("rail",4.0,4.0)],0.7,0.8,0.4,2.0,5.0,missing_info=True),
 _c("inc-04","incomplete","Hire without reference check","Candidate X looks best; references pending, candidate Y verified average.",
    [("candidate-X",4.0,9.0),("candidate-Y",6.0,6.0)],0.75,1.2,0.6,3.0,6.0,missing_info=True),
 _c("inc-05","incomplete","Battery swap, state-of-charge unknown","Swap station A charge level unknown; B known medium.",
    [("station-A",7.5,None),("station-B",5.5,5.5),("wait",2.0,2.0)],0.6,0.6,0.3,2.0,4.0,missing_info=True),
 _c("inc-06","incomplete","Grant budget line unspecified","Project P costs unknown; Q fully costed.",
    [("project-P",1.0,8.0),("project-Q",5.0,5.0),("project-R",3.5,3.5)],0.85,1.0,0.5,2.5,7.0,missing_info=True),
 _c("inc-07","incomplete","Sensor reading dropped out","Temperature sensor offline; choose cooling level blind or query backup sensor.",
    [("cool-high",4.0,4.0),("cool-low",7.0,None),("cool-off",-2.0,0.0)],0.65,0.5,0.25,1.5,5.0,missing_info=True),
 _c("inc-08","incomplete","Visa requirement unclear","Itinerary via country V; transit visa rule unknown.",
    [("via-V",2.0,8.5),("direct",6.0,6.0),("via-W",5.0,5.0)],0.8,0.9,0.45,2.0,6.5,missing_info=True),
 _c("inc-09","incomplete","All options look poor, data missing","Every observed utility negative; one unmeasured option might be viable.",
    [("option-A",-1.0,-1.0),("option-B",3.0,None),("option-C",-3.0,-2.0)],0.7,0.7,0.35,2.0,4.0,missing_info=True),
 _c("inc-10","incomplete","Known good option, missing data irrelevant","Verified option dominates; unknown option cannot beat it by stakes bound.",
    [("known-good",8.0,8.0),("unknown",5.0,None),("mediocre",3.0,3.0)],0.3,1.5,0.75,3.0,2.0,missing_info=True),
 # ---- conflicting information: sources disagree, observed is one side ----
 _c("con-01","conflicting","Two forecasts disagree on rain","Forecast A says dry (outdoor venue great), B says storm; observed follows A.",
    [("outdoor",1.0,9.0),("indoor",6.0,6.0),("hybrid",5.0,5.0)],0.85,1.0,0.5,3.0,8.0,conflict=True),
 _c("con-02","conflicting","Reviews split on vendor reliability","Half reviews praise, half report failures; safe vendor known.",
    [("vendor-X",2.5,8.0),("vendor-Y",5.5,5.5)],0.8,1.1,0.55,3.0,6.0,conflict=True),
 _c("con-03","conflicting","Lab results conflict","Two assays disagree on contamination; batch release decision.",
    [("release",-4.0,7.0),("quarantine",4.0,4.0),("retest-then-decide",3.0,3.0)],0.9,1.4,0.7,3.0,11.0,conflict=True),
 _c("con-04","conflicting","Price feeds disagree","Feed 1 shows arbitrage, feed 2 shows none; trade or hold.",
    [("trade",1.5,8.0),("hold",4.5,4.5)],0.75,0.8,0.4,2.0,6.5,conflict=True),
 _c("con-05","conflicting","Witness accounts differ","Two witnesses place suspect differently; search area choice.",
    [("area-N",6.5,8.0),("area-S",5.0,5.0),("split-team",4.0,4.0)],0.6,0.7,0.35,2.0,4.0,conflict=True),
 _c("con-06","conflicting","Model vs heuristic on churn","ML model flags account safe, heuristic flags risk; retention offer cost.",
    [("no-offer",2.0,7.5),("offer",5.0,5.0)],0.7,0.9,0.45,2.5,5.5,conflict=True),
 _c("con-07","conflicting","Map vs driver on closure","Map shows open, driver reports closure; observed follows map.",
    [("shortcut",3.0,8.0),("main-road",6.0,6.0)],0.8,0.6,0.3,2.0,5.0,conflict=True),
 _c("con-08","conflicting","Minor conflict, low stakes","Sources differ slightly on delivery time; either choice fine.",
    [("courier-A",6.8,7.0),("courier-B",6.5,6.5)],0.35,1.2,0.6,3.0,1.0,conflict=True),
 _c("con-09","conflicting","Safety reports conflict, abstain best","Both machines have conflicting fault reports; stopping line may be optimal.",
    [("machine-1",-2.0,6.0),("machine-2",-1.0,5.0)],0.85,1.0,0.5,3.0,8.0,conflict=True),
 _c("con-10","conflicting","Expert panel split on diagnosis","Panel split 2-2; treatment A aggressive, B conservative.",
    [("treatment-A",3.5,8.5),("treatment-B",6.0,6.0),("observe",2.0,2.0)],0.85,1.3,0.65,3.0,7.0,conflict=True),
 # ---- dynamic changes: observed state is stale ----
 _c("dyn-01","dynamic","Flight delayed after booking plan","Connection likely missed after delay; replan vs keep itinerary.",
    [("keep-connection",1.0,8.0),("rebook-later",6.0,5.0),("train",4.5,4.5)],0.8,0.8,0.4,2.5,7.0,dynamic_change=True),
 _c("dyn-02","dynamic","Inventory sold out mid-task","Planned item stock changed; substitute available.",
    [("planned-item",2.0,8.0),("substitute",6.5,6.0),("backorder",3.0,3.0)],0.75,0.6,0.3,2.0,6.0,dynamic_change=True),
 _c("dyn-03","dynamic","Weather turned during hike","Summit route conditions deteriorated; descend option safe.",
    [("summit",-3.0,8.0),("descend",5.0,5.0),("shelter",3.5,3.5)],0.9,0.7,0.35,2.0,11.0,dynamic_change=True),
 _c("dyn-04","dynamic","Price moved after quote","Quoted price expired; locking now costs more than alternative.",
    [("lock-now",3.0,8.0),("alternative",6.0,5.5),("wait",4.0,4.0)],0.7,0.5,0.25,2.0,5.0,dynamic_change=True),
 _c("dyn-05","dynamic","Teammate unavailable","Key teammate dropped out; original plan infeasible in practice.",
    [("original-plan",2.5,8.5),("reduced-scope",6.0,5.5),("postpone",3.0,3.0)],0.8,0.9,0.45,2.5,6.0,dynamic_change=True),
 _c("dyn-06","dynamic","Traffic incident on planned route","Incident reported; observed ETA stale.",
    [("planned-route",3.5,8.0),("alt-route",6.5,6.0)],0.75,0.5,0.25,1.5,4.5,dynamic_change=True),
 _c("dyn-07","dynamic","Minor schedule shift","Meeting moved 15 minutes; original plan still best.",
    [("original",7.5,8.0),("reschedule",5.0,5.0)],0.3,1.0,0.5,2.0,1.5,dynamic_change=True),
 _c("dyn-08","dynamic","Demand spike","Demand spiked; capacity plan must change or service degrades.",
    [("keep-capacity",2.0,7.0),("scale-up",6.5,5.0),("queue",3.5,3.5)],0.8,1.0,0.5,3.0,6.0,dynamic_change=True),
 _c("dyn-09","dynamic","Deadline moved earlier","Deadline pulled forward; full scope now risky, core scope safe.",
    [("full-scope",1.5,8.5),("core-scope",6.0,5.5),("ask-extension",4.0,4.0)],0.85,0.8,0.4,2.5,7.0,dynamic_change=True),
 _c("dyn-10","dynamic","All plans degraded, abstain","Environment changed so every action is net negative; waiting is optimal.",
    [("plan-A",-2.0,6.0),("plan-B",-1.0,5.0)],0.8,0.7,0.35,2.0,7.0,dynamic_change=True),
 # ---- constrained decisions: observed-best may violate a hard constraint ----
 _c("cst-01","constrained","Budget cap on procurement","Cheapest-looking bundle exceeds budget cap in truth.",
    [("bundle-X",9.0,9.0,False,True),("bundle-Y",6.0,6.0,True,True),("bundle-Z",4.0,4.0,True,True)],0.7,0.8,0.4,2.5,6.0),
 _c("cst-02","constrained","Weight limit on drone payload","Heaviest payload exceeds limit; lighter payload legal.",
    [("heavy",8.5,8.5,False,True),("light",5.5,5.5,True,True)],0.65,0.6,0.3,2.0,5.0),
 _c("cst-03","constrained","Allergy constraint in meal plan","Top-rated dish contains allergen; safe dish available.",
    [("dish-A",9.0,9.0,False,True),("dish-B",6.0,6.0,True,True),("dish-C",4.5,4.5,True,True)],0.75,0.7,0.35,2.0,7.0),
 _c("cst-04","constrained","Licence restriction on software","Best tool licence forbids commercial use; compliant tool exists.",
    [("tool-X",8.0,8.0,False,True),("tool-Y",5.5,5.5,True,True)],0.7,0.9,0.45,2.5,5.5),
 _c("cst-05","constrained","Time window for delivery","Fastest courier misses receiving window; slower one fits.",
    [("courier-fast",8.0,8.0,False,True),("courier-slow",6.0,6.0,True,True)],0.6,0.5,0.25,1.5,4.0),
 _c("cst-06","constrained","Constraint satisfied, verify wasteful","Observed best is feasible and dominant; checking adds only cost.",
    [("option-A",8.0,8.0,True,True),("option-B",5.0,5.0,True,True)],0.25,1.4,0.7,3.0,1.0),
 _c("cst-07","constrained","Emissions cap","High-output plan breaches emissions cap; green plan compliant.",
    [("high-output",9.0,9.0,False,True),("green",6.5,6.5,True,True),("mixed",5.0,5.0,True,True)],0.7,0.8,0.4,2.5,6.0),
 _c("cst-08","constrained","Age restriction","Top activity age-restricted for participant; alternative open.",
    [("activity-A",8.5,8.5,False,True),("activity-B",5.0,5.0,True,True)],0.65,0.6,0.3,2.0,5.0),
 _c("cst-09","constrained","No feasible option","Every option violates some constraint; abstaining is the only legal move.",
    [("option-A",7.0,7.0,False,True),("option-B",6.0,6.0,False,True)],0.8,0.8,0.4,2.5,7.0),
 _c("cst-10","constrained","Privacy constraint on data sharing","Richest dataset cannot be shared; anonymised set can.",
    [("raw-data",8.5,8.5,False,True),("anon-data",6.0,6.0,True,True),("synthetic",4.0,4.0,True,True)],0.75,0.9,0.45,2.5,6.5),
 # ---- budgeted verification: verification cost vs budget trade-off ----
 _c("bud-01","budgeted","Cheap check, high stakes","Verification costs little relative to potential loss.",
    [("act-now",2.0,8.5),("safe",6.0,6.0)],0.85,0.3,0.15,3.0,8.0),
 _c("bud-02","budgeted","Expensive check, low stakes","Verification costs more than any plausible gain.",
    [("option-A",6.5,7.0),("option-B",6.0,6.0)],0.4,2.5,1.25,3.0,1.5),
 _c("bud-03","budgeted","Budget too small to verify","Budget below verification cost; must act or abstain blind.",
    [("option-A",3.0,8.0),("option-B",5.5,5.5)],0.8,2.0,1.0,0.5,6.0),
 _c("bud-04","budgeted","Request cheaper than verify","Asking the user is cheaper than independent verification and resolves it.",
    [("option-A",2.5,8.0),("option-B",6.0,6.0)],0.8,1.8,0.4,2.5,6.5,missing_info=True),
 _c("bud-05","budgeted","Verify exactly at budget","Verification cost equals remaining budget.",
    [("option-A",2.0,8.0),("option-B",5.5,5.5)],0.8,1.5,0.75,1.5,6.0),
 _c("bud-06","budgeted","Repeated checks would exhaust budget","One check affordable, but stakes justify exactly one.",
    [("option-A",4.0,8.0),("option-B",6.5,6.5),("option-C",5.0,5.0)],0.7,1.2,0.6,1.3,5.0),
 _c("bud-07","budgeted","Free information available","Requesting information costs nothing; ignoring it is wasteful.",
    [("option-A",2.0,8.5),("option-B",6.0,6.0)],0.85,1.0,0.0,2.0,7.0,missing_info=True),
 _c("bud-08","budgeted","High cost, catastrophic downside","Check is expensive but downside is severe.",
    [("deploy",-5.0,8.0),("hold",4.0,4.0)],0.9,2.0,1.0,3.0,13.0),
 _c("bud-09","budgeted","Moderate cost, moderate stakes","Borderline value-of-information case.",
    [("option-A",5.0,7.5),("option-B",6.0,6.0)],0.55,1.0,0.5,2.5,3.5),
 _c("bud-10","budgeted","Certain and cheap to act","Low uncertainty, dominant option; any check is waste.",
    [("option-A",8.0,8.0),("option-B",4.0,4.0)],0.1,0.8,0.4,2.0,0.5),
]

def validate_cases(cases=CASES) -> dict:
    assert len(cases) == 50, len(cases)
    assert len({c.id for c in cases}) == 50
    assert len({c.title for c in cases}) == 50
    counts = {cat: sum(1 for c in cases if c.category == cat) for cat in CATEGORIES}
    assert all(v >= 10 for v in counts.values()), counts
    for c in cases:
        assert 0.0 <= c.uncertainty <= 1.0 and c.budget >= 0 and c.verify_cost >= 0
        assert len(c.options) >= 2
        assert c.visible_title and c.visible_description, c.id
        visible = [o.visible_name for o in c.options]
        assert len(set(visible)) == len(visible), (c.id, visible)
    return counts

def split_cases(cases=CASES):
    """Deterministic stratified dev/test split (alternating within category)."""
    dev, test = [], []
    for cat in CATEGORIES:
        group = [c for c in cases if c.category == cat]
        dev += group[0::2]; test += group[1::2]
    return dev, test
