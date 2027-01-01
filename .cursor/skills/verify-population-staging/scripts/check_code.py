#!/usr/bin/env python3
"""Check staged population changes on the real ambr.Model.

Each property is driven through the public API. Exit 0 only when every
property holds. Print a short counterexample in Model terms on failure.
"""

from __future__ import annotations

import sys
from typing import List

import ambr as am


def ids(model: am.Model) -> List[int]:
    return sorted(int(i) for i in model.agents.ids.to_list())


def fail(message: str) -> None:
    print("FAIL:", message)
    raise SystemExit(1)


class Probe(am.Model):
    def setup(self):
        self.add_agents(3, energy=1)
        self.during = None
        self.scenario = self.p.get("scenario", "stage")

    def step_vectorized(self):
        mode = self.scenario
        if mode == "stage":
            self.remove_agents(ids=[0])
            self.spawn_agents(2, energy=5)
            self.during = ids(self)
        elif mode == "mask_then_spawn":
            self.remove_agents(mask=[True, True, True])
            self.spawn_agents(1, energy=9)
            self.during = ids(self)
        elif mode == "fail":
            self.remove_agents(ids=[0])
            self.spawn_agents(1, energy=4)
            self.during = ids(self)
            raise RuntimeError("scratch failure")
        elif mode == "flush":
            self.remove_agents(ids=[1])
            self.spawn_agents(1, energy=7)
            self.flush_population_changes()
            self.during = ids(self)
        elif mode == "outside":
            self.during = ids(self)


def check_stage() -> None:
    model = Probe({"scenario": "stage", "steps": 1, "show_progress": False, "seed": 0})
    model.run()
    if model.during != [0, 1, 2]:
        fail(
            "during step, spawn_agents/remove_agents changed the live roster: "
            f"saw {model.during}, expected [0, 1, 2]"
        )
    after = ids(model)
    if after != [1, 2, 3, 4]:
        fail(
            "step boundary applied the wrong roster: "
            f"saw {after}, expected [1, 2, 3, 4] "
            "(remove 0, then spawn two agents with fresh ids)"
        )


def check_newborns_survive_mask() -> None:
    model = Probe({"scenario": "mask_then_spawn", "steps": 1, "show_progress": False, "seed": 0})
    model.run()
    if model.during != [0, 1, 2]:
        fail(f"mask+spawn changed the roster during the step: saw {model.during}")
    after = ids(model)
    if after != [3]:
        fail(
            "same-step remove-all mask then spawn did not keep only the newborn: "
            f"saw {after}, expected [3]"
        )
    energy = [int(v) for v in model.agents.energy.to_list()]
    if energy != [9]:
        fail(f"newborn energy was {energy}, expected [9]")


def check_failed_step_discards() -> None:
    model = Probe({"scenario": "fail", "steps": 1, "show_progress": False, "seed": 0})
    try:
        model.run()
    except RuntimeError as exc:
        if "scratch failure" not in str(exc):
            raise
    else:
        fail("failing step did not raise")
    after = ids(model)
    if after != [0, 1, 2]:
        fail(
            "failed step left staged births or deaths applied: "
            f"saw {after}, expected [0, 1, 2]"
        )


def check_flush_immediate() -> None:
    model = Probe({"scenario": "flush", "steps": 1, "show_progress": False, "seed": 0})
    model.run()
    if model.during != [0, 2, 3]:
        fail(
            "flush_population_changes did not apply removals then spawns mid-step: "
            f"saw {model.during}, expected [0, 2, 3]"
        )


def check_outside_step_immediate() -> None:
    model = Probe({"scenario": "outside", "show_progress": False, "seed": 0})
    model._ensure_setup()
    model.remove_agents(ids=[2])
    if ids(model) != [0, 1]:
        fail(f"remove_agents outside a step was not immediate: saw {ids(model)}")
    created = model.spawn_agents(1, energy=8)
    if ids(model) != [0, 1, 3]:
        fail(f"spawn_agents outside a step reused an id or delayed birth: saw {ids(model)}")
    if created is None:
        fail("spawn_agents outside a step returned no view")


def check_ids_never_reused() -> None:
    model = Probe({"scenario": "stage", "steps": 1, "show_progress": False, "seed": 0})
    model.run()
    model.remove_agents(ids=[3])
    model.spawn_agents(1, energy=1)
    after = ids(model)
    if 3 in after:
        fail(f"removed id 3 came back: {after}")
    if after != [1, 2, 4, 5]:
        fail(f"id floor after reuse check was {after}, expected [1, 2, 4, 5]")


def main() -> int:
    checks = [
        check_stage,
        check_newborns_survive_mask,
        check_failed_step_discards,
        check_flush_immediate,
        check_outside_step_immediate,
        check_ids_never_reused,
    ]
    for check in checks:
        check()
        print("PASS:", check.__name__)
    print("PASS: all population-staging properties on ambr.Model")
    return 0


if __name__ == "__main__":
    sys.exit(main())
