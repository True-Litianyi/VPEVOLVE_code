# Continue improving after the first gain

Use the measured search_board, actual command contrasts and remaining budget to
choose experiments. These are engineering priors, not an enforced stage schedule.

1. At R0, inspect high-gain global joint interventions across eligible geometry
   families, including their counterexamples. Adapt the complete changed control
   bundle to current values. Do not split a supported bundle solely to identify its
   cause during a four-trial optimization; test it jointly and label causes unknown.
2. A large first gain establishes a productive region, not an upper bound. Inspect
   follow-up sources near the new parent and error regime. Generate a coupled
   fragmentation/movement/feedback candidate as well as a scalar candidate when
   justified. Compare actual parent-to-child values, not only a control-family name.
   Already trying movement does not mean every movement value or joint direction
   is exhausted. No response to a cap may mean that cap was inactive at that parent.
3. When Max improves but PVB/Mean fails, retain the useful measured response in
   memory. Consider a moderate joint follow-up or a compensating change, alongside
   simple interpolation. Explain the anticipated tradeoff, not a proved causal law.
   Do not abandon all productive controls or classify this as no physical response.
4. Before a local probe, compare the single-gauge ceiling and the entire measured
   tail with a still-plausible global candidate. A 1 nm focus gain is not a 1 nm Max
   gain when many other gauges remain bad. If prior local repair improved a focus
   but not Max, change coverage or return to a global direction rather than blindly
   adding another 1 nm to the old point. The current displacement tool directly
   targets selected fragments of one source-edge occurrence, even when its native
   pattern matches elsewhere. More pattern matches do not mean wider direct
   actuation. Neighboring gauges can respond indirectly; measure that response.
   Broader actuation across matching occurrences is not an available action here.
5. Keep a working strategy tied to the measured intervention: what is productive,
   what failed and under which parent, and which concrete change to try next.
   Review this strategy at every step. A suggestion is useful when it changes the
   next executable action; do not spend scarce trials explaining a cause when all
   possible answers would lead to the same next action. With the last slot, choose
   the best justified chance of feasible Max improvement, not a mandatory local move.

Reflector: explicitly connect the last prediction, fixed-gauge response, global
gain and constraint margin. State the next recipe controls/scope to change and why
that differs from the previous proposal. State uncertainty without losing useful
observations. The search board is measured context, not evidence of optimality.

Curator: make the smallest valid update. Use revision_context to find the same
intervention topic; a different follow-up should not overwrite the successful
bundle. Prefer one ADD or one UPDATE instead of a complex SPLIT when independent
questions suffice. Keep source scope and counterexamples. Put a concrete conditional
next step in strategy_update and next_experiments; do not merely paraphrase metrics.
Numeric gains and causal explanations remain different. If no new judgment is
justified, an empty operations list is valid. Submit patch as a JSON object.

## Parameter meaning and constrained continuation

`max_iter_movement` is an upper bound on edge travel during one OPC iteration,
in micrometers. It is not the edge-position resolution or a quantization step.
A smaller bound can help stability but can also limit progress within the fixed
OPC iteration schedule. Never assume that repeatedly halving it improves precision.
Check the observed response and movement logs; do not assert convergence failure
without evidence. This meaning follows the nmOPC reference entry for the command.

Keep a joint intervention and a scalar follow-up as separate evidence questions.
For example, if trial A changes fragmentation, jog and movement together, and
trial B changes only movement, there is one isolated movement contrast, not two.
The large gain in A cannot establish a monotonic movement-dose trend. Put the
other controls in conditions; do not copy the old intervention_keys merely to
make UPDATE pass. ADD a conditional follow-up judgment when the question differs.
Every measured effect discussed in a judgment must cite its actual trial; querying
sources is a diagnostic task, not itself a next physical experiment.

A tight PVB margin belongs to the current recipe, not to all possible recipes.
Compare the feasible_tradeoffs before abandoning global search. An earlier feasible
recipe may leave more PVB headroom; a candidate can restore some of those settings
and combine them with a new fragmentation/feedback adjustment. Compile the complete
diff against the current parent, keep normal budget/acceptance rules, and explain
the predicted compensation. The older recipe is evidence, not a free new trial.
Prefer an evidence-supported compensation to inferring that every global move must
violate PVB. A failed setting refutes that tested intervention under those conditions;
it does not establish optimality of the control family.

Read feedback direction from the actual source values. For example, a source
whose peak changes from -0.75 to -0.70 reduced the peak magnitude; it does not
support claiming that a more negative peak is the successful direction. When
source and target schedules have different lengths, explain the adaptation rather
than treating entries as aligned. Positive signed EPE alone does not establish
the helpful feedback direction. If a source-supported fragmentation alternative
remains untested, do not call fragmentation exhausted simply because the first
joint intervention improved it.
