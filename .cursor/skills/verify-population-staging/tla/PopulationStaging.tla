---- MODULE PopulationStaging ----
(* Staged births and deaths for ambr.Model.

   Code:
     src/ambr/model.py
       Model.run_step sets _in_step, runs the step body, then
       _flush_staged_population.
       Model.spawn_agents appends to _staged_spawns while _in_step.
       Model.remove_agents appends to _staged_removals while _in_step.
       Model._apply_staged_population applies removals, then spawns.
       Population._next_id / _id_floor never reuse a removed id.
       A failed step clears _staged_removals and _staged_spawns.
       Outside a step, spawn and remove apply immediately.
       flush_population_changes applies pending changes immediately.
*)
EXTENDS Integers, FiniteSets

CONSTANTS MaxId, MaxSpawnPerStep

VARIABLES live, entryLive, stagedRemove, stagedSpawn, inStep, nextId, usedIds, removedIds

vars == <<live, entryLive, stagedRemove, stagedSpawn, inStep, nextId, usedIds, removedIds>>

Ids == 0..MaxId

SpawnIds(start, n) == {i \in Ids: start <= i /\ i < start + n}

Init ==
  /\ live = {0, 1}
  /\ entryLive = {0, 1}
  /\ stagedRemove = {}
  /\ stagedSpawn = 0
  /\ inStep = FALSE
  /\ nextId = 2
  /\ usedIds = {0, 1}
  /\ removedIds = {}

BeginStep ==
  /\ ~inStep
  /\ nextId <= MaxId
  /\ inStep' = TRUE
  /\ entryLive' = live
  /\ UNCHANGED <<live, stagedRemove, stagedSpawn, nextId, usedIds, removedIds>>

Spawn ==
  /\ inStep
  /\ stagedSpawn < MaxSpawnPerStep
  /\ nextId + stagedSpawn <= MaxId
  /\ stagedSpawn' = stagedSpawn + 1
  /\ UNCHANGED <<live, entryLive, stagedRemove, inStep, nextId, usedIds, removedIds>>

Remove(i) ==
  /\ inStep
  /\ i \in live
  /\ stagedRemove' = stagedRemove \cup {i}
  /\ UNCHANGED <<live, entryLive, stagedSpawn, inStep, nextId, usedIds, removedIds>>

Flush ==
  /\ inStep
  /\ LET remaining == live \ stagedRemove
         newbornCount == stagedSpawn
         newborns == SpawnIds(nextId, newbornCount)
     IN /\ live' = remaining \cup newborns
        /\ usedIds' = usedIds \cup newborns
        /\ nextId' = nextId + newbornCount
        /\ entryLive' = remaining \cup newborns
        /\ removedIds' = removedIds \cup stagedRemove
  /\ stagedRemove' = {}
  /\ stagedSpawn' = 0
  /\ inStep' = FALSE

FailStep ==
  /\ inStep
  /\ live' = entryLive
  /\ stagedRemove' = {}
  /\ stagedSpawn' = 0
  /\ inStep' = FALSE
  /\ UNCHANGED <<entryLive, nextId, usedIds, removedIds>>

ImmediateSpawn ==
  /\ ~inStep
  /\ nextId <= MaxId
  /\ live' = live \cup {nextId}
  /\ usedIds' = usedIds \cup {nextId}
  /\ nextId' = nextId + 1
  /\ entryLive' = live \cup {nextId}
  /\ UNCHANGED <<stagedRemove, stagedSpawn, inStep, removedIds>>

ImmediateRemove(i) ==
  /\ ~inStep
  /\ i \in live
  /\ live' = live \ {i}
  /\ entryLive' = live \ {i}
  /\ removedIds' = removedIds \cup {i}
  /\ UNCHANGED <<stagedRemove, stagedSpawn, inStep, nextId, usedIds>>

MidFlush ==
  /\ inStep
  /\ LET remaining == live \ stagedRemove
         newbornCount == stagedSpawn
         newborns == SpawnIds(nextId, newbornCount)
     IN /\ live' = remaining \cup newborns
        /\ usedIds' = usedIds \cup newborns
        /\ nextId' = nextId + newbornCount
        /\ entryLive' = remaining \cup newborns
        /\ removedIds' = removedIds \cup stagedRemove
  /\ stagedRemove' = {}
  /\ stagedSpawn' = 0
  /\ UNCHANGED inStep

Next ==
  \/ BeginStep
  \/ Spawn
  \/ \E i \in Ids: Remove(i)
  \/ Flush
  \/ FailStep
  \/ ImmediateSpawn
  \/ \E i \in Ids: ImmediateRemove(i)
  \/ MidFlush

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ live \subseteq Ids
  /\ entryLive \subseteq Ids
  /\ stagedRemove \subseteq Ids
  /\ stagedSpawn \in 0..MaxSpawnPerStep
  /\ inStep \in BOOLEAN
  /\ nextId \in 0..(MaxId + 1)
  /\ usedIds \subseteq Ids
  /\ removedIds \subseteq Ids

(* During a step, spawn/remove must not change the live roster until flush. *)
RosterStable ==
  inStep => live = entryLive

(* Live ids were issued; a removed id never returns. *)
NoReuse ==
  /\ live \subseteq usedIds
  /\ \A i \in usedIds: i < nextId
  /\ removedIds \subseteq usedIds
  /\ live \cap removedIds = {}

(* Staged removals only name agents that were live at the last roster snapshot. *)
StagedFromLive ==
  stagedRemove \subseteq entryLive

Inv == TypeOK /\ RosterStable /\ NoReuse /\ StagedFromLive
====
