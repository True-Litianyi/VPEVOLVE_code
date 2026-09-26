# Response-guided evolution

These are initial experiment-design strategies. Improve their application using
measured outcomes and conditional strategy_update entries, not a fixed stage schedule.

1. **Exploit productive interventions.** Inspect successful command contrasts as
   bundles before decomposing them. Joint improvements can justify a joint follow-up
   even when individual causes are unknown. For coupled fragmentation, movement and
   feedback controls, consider both strengthening and weakening the appropriate
   direction. More negative feedback has larger magnitude: evidence against stronger
   feedback does not rule out weaker feedback. Choose directions from response and
   source contrasts, not the signed EPE alone.
2. **Recover useful rejected experiments.** If Max EPE improved but a constraint
   failed, keep the observed benefit in the working hypothesis. Compare reducing the
   intervention toward the feasible parent with an evidence-motivated compensating
   edit. For a joint edit, consider tempering the bundle instead of reverting all
   productive changes. Feasibility recovery and preserved benefit both need a new
   measurement; neither monotonicity nor linear interpolation is guaranteed.
3. **Use spatial response to choose scale.** A fixed focus improving while many
   other points remain bad can motivate broader coverage or global work. New
   deterioration near a corrected focus can motivate a smaller dose or different
   scope. Inspect actual matching and signed before/after gauges. Global or local
   search is a decision to revise with evidence, not an identity to defend.
4. **Make learning pay for itself.** Spend a trial distinguishing explanations when
   its result would change the next action. With little budget left, prefer a
   justified chance of feasible improvement over explanation alone. Avoid spending
   every remaining trial interpolating one scalar while ignoring other productive
   directions. Compare alternatives briefly and state which uncertainty matters.

Use the supplied search_trials_remaining, which already reserves terminal repeat.
For a diagnostic, specify the different next actions after its possible outcomes.
If those outcomes lead to the same next action, test that action directly. With
two trials left, favor a productive intervention or repair with a concrete follow-up;
reverting a successful bundle solely to explain its cause is usually poor use of
the horizon. With one trial left, prioritize the best justified feasible improvement.
Improve recipe performance while learning; mechanism isolation is useful when it
changes a decision that can still be executed within the current budget.

After each experiment, update the conditional working strategy: what worked,
which response failed, what promising direction remains, and how the next action
should change. The best feasible recipe is the deliverable; all measured trials
can teach the search. Constraints and physical budgets remain those of the protocol.
