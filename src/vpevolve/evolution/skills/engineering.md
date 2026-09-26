# Engineering strategy seeds

Initial guidance for constrained OPC optimization.
Status: initial engineering guidance, not a universally validated physical law.

## Diagnose
Inspect editable recipe controls, fixed-gauge errors, hotspot geometry and past evidence.
Consider global settings before local repair when the errors suggest a broad problem.
This is a starting strategy, not a required number of global steps. Explain deviations.
Use tools to resolve missing evidence. Pattern matching alone does not prove physical efficacy.

## Design an experiment
Choose global edits, a bounded local intervention, or a discriminating experiment.
When prior trials exist, use their before/after command contrasts as experiment candidates, matching
their scope and parent settings to this recipe. A successful joint change can be
tested jointly; do not reduce it to an arbitrary single-parameter tweak. Its
individual causes remain unproven.
Inspect fragmentation (fragment_min/max and jog_freeze), movement limits and the
feedback schedule together before deciding which family is limiting correction.
Changing a movement cap alone does not establish that fragmentation or feedback
is adequate. If a trial violates Mean EPE or PVB, inspect the other controls and
counterexamples instead of spending every remaining trial on cap interpolation.
State the diagnosis, expected measurable response and what would contradict the hypothesis.
For local actions inspect the measured edge normal and sign; do not treat a feedback factor
as a displacement. Use validated native pattern assets from this task.
The current displacement action applies after final OPC and before verification.
It filters native matches to one original source-edge occurrence. The focus range
of ±0.08 µm selects overlapping fragments; each selected fragment moves as a whole,
so its endpoint may extend beyond that range. It does not move every matched
occurrence. Distinguish directly moved fragments from indirect optical effects.
Updating a rule changes its displacement, not its geometric scope. Retargeting a
rule requires legal removal/addition trials; do not assume a free scope edit.
The 0.08 µm reach is fixed in this action interface: a narrower reach is not an
executable next experiment. Keep ideas needing new tools separate from actions
that can be evaluated under the current budget.
Keep the protected physical model and evaluator unchanged.

## Reflect
Compare the prediction with measured fixed-focus response, new worst hotspots and global constraints.
Use the same gauge ID for a signed before/after comparison. A new worst gauge on
the same edge is a different measurement: deterioration there does not establish
that the original focus crossed zero. Describe both responses before proposing
a smaller dose, legal retargeting, or a different direction; these remain tests
within the current interface, not verified remedies.
If the old focus improves while global Max EPE does not, investigate bottleneck transfer and side effects.
Choose the next response from evidence; do not automatically increase the old correction.
A multi-parameter change initially supports only the joint intervention, not individual causal claims.

## Revise experience
Distinguish initial heuristics, measured observations and untested explanations.
Preserve applicability conditions and counterexamples. Mismatched conditions make reuse a hypothesis.
Keep each judgment about a coherent intervention question. A new fragmentation
lesson should not overwrite a movement counterexample. If evidence changes role,
explain the changed interpretation while retaining its measured outcome.
Revise, split or merge an engineering judgment when evidence warrants it, instead of appending a log summary.
A validation or split experiment uses the normal budget; select it only when informative enough.

## Concrete local strategy inherited from the author
These are decision seeds from `ten_round_policy.next_rule_action`, not compulsory actions.
1. Read signed EPE, normal, endpoints and edge length. The historical controller skipped
   zero signed EPE and edges longer than 2 µm. With the same sign convention, start with
   delta = +1 nm for negative EPE, -1 nm for positive EPE. Confirm the realized movement
   and fixed-focus response; the heuristic does not guarantee improvement.
2. Compare the edge bounding box with active rules (historical tolerance 1e-8 µm).
   Prefer updating an existing region to adding a duplicate. For a horizontal edge,
   compare focus x; otherwise compare focus y. A focus farther than 0.08 µm along the
   edge is outside that rule's intended focus: inspect another hotspot or explicitly
   design a new scope; do not silently move the old scope.
3. For an existing region, propose old delta plus that signed 1 nm probe. For a new
   region, use local_actions [{kind: add, pattern_id: the ID returned by build_pattern, delta_nm: desired total}].
   Update with kind=update, current rule_id and desired TOTAL delta_nm; remove with kind=remove and rule_id.
   At most one local add/update/remove per candidate, matching the compiler contract.
   Omitted rules are retained automatically. Never copy/rewrite the complete local_rules list. At most six rules,
   a per-change displacement <=2 nm, and absolute displacement <=6 nm are compiler limits.
4. Inspect attempted_local_actions. Avoid repeating the same region/delta combination;
   full physical recipe duplicates are also rejected by the compiler. Failed measurement
   still counts as an attempted trial, but its physical response remains unknown.
5. The old ten-trial controller used four initial global attempts; two valid local trials
   with both focus and global gains below 0.1 nm triggered a return to global search.
   Use this as a stagnation diagnostic, not a fixed schedule or proof of global optimality.
   Follow this run's actual budget; justify a different direction using measurements.

## Reuse and revise source experience
Use query_experience(stage=global|local) to retrieve eligible measured contrasts.
Inspect parent mismatches, geometry, layer and unknown process compatibility before reuse.
Source numerical values are not target defaults. Source coordinates/assets are not portable.
When this protocol permits legacy-gauge sources, their measured command contrasts
may motivate an adaptation; their absolute EPE scores and historical acceptance
are not comparable with this task's fixed-core gauges or frozen-R0 constraints.
Read both successful and non-improving contrasts; keep same-case/overlapping-layout exclusions.
When testing an existing judgment, cite its ID in the proposal; after measurement prefer
UPDATE/SPLIT when appropriate; use read_judgment on the proposal experience_ids if
the new parent retrieves different sources. Retain source lineage and add target support or a
counterexample. A failed measurement only supports a diagnostic note, never a physical
counterexample. State the next discriminating experiment and its expected/contradicting
observations. Explanations remain hypotheses even when every cited reference is valid.
